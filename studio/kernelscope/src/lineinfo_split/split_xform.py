"""The Splitter: lowers one statement's expression tree into temps, one sub-expression per line."""
from __future__ import annotations

import ctypes
import itertools
import os
import re
import weakref
from typing import List, Optional, Tuple

import clang.cindex as C
from .split_nodes import (OpaqueStatement, Part, UnknownNodeKind, UnreliableExtent, _ARITH_BINOPS,
    _ARRAY_TYPE_KINDS, _BINOP_SPELLINGS, _BUILTIN_VAR_READ, _CAST_KINDS, _COMPOSABLE_BINOPS, _Emit,
    FUNC_KINDS, _FLOAT_KINDS, _FLOAT_RECORDS, _LEAF_KINDS, _NONWRITING_BINOPS, _PURE_BINOPS,
    _PURE_LITERAL_KINDS, _PURE_UNOPS, _Probe, _RoundedCopy, _SCALAR_KINDS, _StmtXform, _VAR_ATTR_KINDS,
    _array_element_type, _canonical_kind, _children, _crosses_directive, _for_header,
    _is_dependent, _is_floating, _is_scalar, _kind_is_expression, _lex_file,
    _paren_operand, _realpath_cached, _record_value_copyable, _strip_parens, _tokens_between,
    _toplevel_assign, _unary_ops, _unary_spelling, _unwrap, _void_type, _volatile,
    constexpr_macro_probe, safe_kind)
from . import asm_lines


_TO_SEMI = re.compile(rb"[ \t\r\n]*;")
#: the Part op of each line an asm statement's layout gives a Part of its own (asm_lines.asm_layout):
#: a template line, which owns the SASS of its instructions, and an operand, which owns its glue
_ASM_PIECE_OPS = {"ptx": "asm_line", "operand": "asm_operand"}
#: a name Inline SASS's rewriter generates (pipeline_rows._GLUE_TEXT_RE)
_IS_GLUE_NAME = re.compile(rb"__is\d+_")
#: the marker loop's exit (inline_sass.rewrite._LOOP_EXIT): the one generated statement whose helper
#: name is inside a literal, and in a block with no binders the only one on the loop's line
_IS_LOOP_EXIT = re.compile(r'\basm\s+volatile\s*\(\s*"// __is\d+_loop_exit"\s*\)')
_LOOP_EXIT_LITERAL = re.compile(r'"// __is\d+_loop_exit"')


# Splitter._effects: what an inline operand may do that a hoisted one could reorder
_WRITES, _VOLATILE = 1, 2
# the binary operators whose left operand C++17 evaluates first, overloaded or not (as is a
# subscript's base); clang's kinds for them: PtrMemD, PtrMemI, Shl, Shr
_SEQUENCED_OPS = frozenset({"<<", ">>", ".*", "->*"})
_SEQUENCED_KINDS = frozenset({1, 2, 8, 9})
# clang's CXBinaryOperatorKind of the operators the product rules ask about (Splitter._binop), so
# that a macro-spelled one (`#define MULEQ *=`) reads as the operator it is
_BINOP_BY_KIND = {3: "*", 4: "/", 6: "+", 7: "-", 22: "=", 23: "*=", 24: "/=", 26: "+=", 27: "-=",
                  33: ","}
# the product types whose probe takes a copy (runtime/lis_probe.cuh's __lis_rn_mul, which
# multiplies in the type `a * b` has), with the type an operand is bound to
_COPY_TYPES = {"FLOAT": "float", "DOUBLE": "double"}
# calls whose floating result may hold a product the compiler can still fuse into an add, even
# from a system header: __hmul and __hmul2 (mul.f16 and mul.bf16 without .rn), operator* (how
# cuda_fp16.h and cuda_bf16.h spell `a * b` of two halves), operator[] (a reference to storage
# that may live in registers), and __fdividef (div.approx.f32, which ptxas lowers to a reciprocal
# and a multiply)
_PRODUCT_CALLS = frozenset({"__hmul", "__hmul2", "operator*", "operator[]", "__fdividef"})
# The math functions whose fast-math form ends in a multiply that nvcc can fuse into the caller's
# add: __logf and __log10f scale lg2.approx by a constant, and __tanf divides __sinf by __cosf. A
# user kernel builds with --use_fast_math unless it asks otherwise (rsi_core.mathmode), and the
# split cannot tell, so each spelling counts (logf, log10f, tanf, the float overloads of log, log10
# and tan, which call them, and the intrinsics), the double ones too.
_FAST_MATH_PRODUCT_CALLS = frozenset({"logf", "log10f", "tanf", "log", "log10", "tan",
                                      "__logf", "__log10f", "__tanf", "fdividef"})
# why a call has no record, as a trace says it (`line 5: `sq(a)` is not recorded: <why>`)
RETURNS_PRODUCT = "the trace cannot rule out that it returns a product that nvcc fuses into a later add"
#: the same for a struct or vector it returns that may hold a product, by what it may hold (Splitter._held)
RETURNS_RECORD = {
    frozenset({"product"}): "the trace cannot rule out that the struct or vector it returns holds a "
                            "product that nvcc fuses into a later add",
    frozenset({"product", "address"}): "the trace cannot rule out that the struct or vector it returns "
                                       "holds a product that nvcc fuses into a later add, or the "
                                       "address of a local that lives in a register",
}
USES_ADDRESS = ("an address it uses or returns may be a local's, as far as the trace can tell, and "
                "recording it could move that local from a register into memory")
# operators that only read their operands, and operator names that run code
_NONWRITING_OPS = frozenset(_NONWRITING_BINOPS | {"!", "~", "[]", "->"})
_CALLING_OPS = frozenset({"()", "new", "delete", "new[]", "delete[]", "co_await"})
# clang's own operator kinds (clang 17+), so a macro-hidden operator reads exactly: the
# CXBinaryOperatorKind range Assign..OrAssign, the CXUnaryOperatorKind range PostInc..PreDec
_OP_KIND_FNS: dict = {}
_WRITING_OP_KINDS = {"Binary": range(22, 33), "Unary": range(1, 5)}
_CALL_PAREN_RE = re.compile(rb"\s*\(")       # a function-like macro use's argument list
# A literal as the source spells it: a pp-number, a character or string literal with any prefix,
# true, false or nullptr. Any other text at a literal's extent is a macro that expands to it
# (`__COUNTER__`, `HALF`), and a macro may expand to another value each time it is spelled.
_LITERAL_SPELLING = re.compile(r"\.?[0-9][\w.'+-]*|(?:u8|[uUL])?R?['\"].*|true|false|nullptr", re.S)
# One left-to-right scan: a comment (a line comment runs on through backslash-newline splices),
# else a token kept whole as group 1 (a raw, string or char literal, which can hold "//", or a
# pp-number: `1'000` opens no char literal).
_COMMENT_OR_TOKEN = (r"//(?:\\\r?\n|[^\n])*|/\*.*?\*/|((?<!\w)(?:u8|[uUL])?R\"([^()\\\s]{0,16})\(.*?\)\2\""
                     r"|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|(?<!\w)\.?\d(?:'?[\w.]|[eEpP][+-])*)")


def strip_comments(text: str) -> str:
    """``text`` with its line splices joined (as the compiler does first, so a spliced
    identifier counts) and every comment blanked: a word quoted in a comment is no identifier."""
    return re.sub(_COMMENT_OR_TOKEN, lambda m: m.group(1) or " ", re.sub(r"\\\r?\n", "", text),
                  flags=re.S)


def names_inline_sass_glue(src: bytes, lo: int, hi: int) -> bool:
    """Whether ``src[lo:hi]`` is an Inline SASS marked twin's glue: it names the rewriter's
    ``__isN_`` helpers outside its comments and literals (``int v /* __is0_ */ = 0;`` names none),
    or it is the marker loop's exit."""
    if _IS_GLUE_NAME.search(src, lo, hi) is None:
        return False
    text = re.sub(r"\\\r?\n", "", src[lo:hi].decode("latin-1"))    # line splices joined first
    # every comment and literal blanked, the exit's own literal kept (inside a raw string it is
    # part of that string, and blanked with it)
    code = re.sub(_COMMENT_OR_TOKEN, lambda m: m.group(0) if _LOOP_EXIT_LITERAL.fullmatch(m.group(0))
                  else " ", text, flags=re.S)
    if _IS_LOOP_EXIT.search(code):
        return True
    return _IS_GLUE_NAME.search(_LOOP_EXIT_LITERAL.sub(" ", code).encode("latin-1")) is not None


def on_inline_sass_glue_line(src: bytes, off: int) -> bool:
    """Whether byte ``off`` of ``src`` lies on a glue line of an Inline SASS marked twin: a line
    that holds the rewriter's glue, as every line it generates does (the marker loop's own stores
    name no helper, but they share the loop's line, and so does its exit)."""
    hi = src.find(b"\n", off)
    return names_inline_sass_glue(src, src.rfind(b"\n", 0, off) + 1, len(src) if hi < 0 else hi)


def temp_re(prefix: str) -> "re.Pattern":
    """The temps ``<prefix><digits>`` of emitted code, as group 3. A comment or a literal
    matches whole with group 3 unset: a comment quoting a temp's name is never renamed."""
    return re.compile(rf"{_COMMENT_OR_TOKEN}|\b({re.escape(prefix)}\d+)\b", re.S)


def _op_kind(n: "C.Cursor", which: str) -> int:
    """clang's own CX<which>OperatorKind of ``n`` (Binary or Unary), so a macro-hidden operator
    reads exactly; 0 when this libclang lacks clang_getCursor<which>OperatorKind or does not know."""
    fn = _OP_KIND_FNS.get(which)
    if fn is None:
        try:
            fn = getattr(C.conf.lib, f"clang_getCursor{which}OperatorKind")
            fn.argtypes, fn.restype = [C.Cursor], ctypes.c_int
        except Exception:
            fn = False
        _OP_KIND_FNS[which] = fn
    return fn(n) if fn else 0


def _qualify_scoped_alias(t: "C.Type", sp: str) -> str:
    """``sp`` for a temp whose type is a typedef or alias (behind any pointers) declared in a
    class or namespace. clang spells it as written, which resolves only inside that scope (the reported case:
    gemv's `Gemv_params::index_t` came out as `index_t`, or `S::I` for `ns::S::I`).

    Only a spelling that is the alias's name, bare or under a plain qualifier that ends its
    scope, is replaced: one written through another alias or inside template arguments
    (`C::V::idx`, `Ptr<S::type>::type`) already names it where the source did, and so does a
    function-local alias. An alias of a builtin type (`long long`, `const float *`) takes the
    canonical spelling, which no nearer declaration, macro or private scope can capture. Any
    other takes its full name from the global scope (`::ns::S::P`), unless that name could
    resolve elsewhere or not at all (an anonymous namespace, a local, unnamed, private or
    template class in the scope), when the source's spelling stays."""
    whole = t
    for _ in range(8):
        if t.kind.name != "POINTER":
            break
        t = t.get_pointee()
    c = whole.get_canonical()
    for _ in range(8):
        if c.kind.name != "POINTER":
            break
        c = c.get_pointee()
    builtin = c.kind.value in range(C.TypeKind.VOID.value, C.TypeKind.NULLPTR.value + 1)
    if t.kind.name == "AUTO":
        # `auto idx = p.idx;` spells what it deduced as written, with no declaration to read
        return whole.get_canonical().spelling if builtin else sp
    d = t.get_declaration()
    if safe_kind(d) not in ("TYPEDEF_DECL", "TYPE_ALIAS_DECL") or not d.spelling:
        return sp
    m = re.fullmatch(r"((?:(?:const|volatile)\s+)*)((?:\w+::)*)" + re.escape(d.spelling)
                     + r"((?:\s|\*|\bconst\b|\bvolatile\b)*)", sp)
    if m is None:
        return sp
    scope: List[str] = []
    named = True                            # can `::a::b::name` name it from anywhere?
    p, member = d.semantic_parent, d
    while safe_kind(p) != "TRANSLATION_UNIT":
        k = safe_kind(p)
        if k in ("STRUCT_DECL", "CLASS_DECL", "UNION_DECL"):
            # a specialization's display name spells its arguments as written (`S<Tag>`)
            named &= bool(p.spelling) and "(" not in p.spelling \
                and "<" not in (p.displayname or "") \
                and member.access_specifier.name not in ("PRIVATE", "PROTECTED")
            scope.append(p.spelling)
        elif k == "NAMESPACE":
            named &= bool(p.spelling)
            scope.append(p.spelling)
        elif k in ("FUNCTION_DECL", "CXX_METHOD", "CONSTRUCTOR", "DESTRUCTOR",
                   "FUNCTION_TEMPLATE", "LAMBDA_EXPR"):
            if not scope:
                return sp                   # a function-local alias: right where it is used
            named = False                   # a local class: a nearer one could take its name
            break
        elif k != "LINKAGE_SPEC":
            named = False
            scope.append("")
        p, member = p.semantic_parent, p
    full = list(reversed(scope)) + [d.spelling]
    written = (m.group(2) + d.spelling).split("::")
    if not scope or len(written) > len(full) or full[-len(written):] != written:
        return sp
    if builtin:
        return whole.get_canonical().spelling
    if len(written) == len(full):
        return sp
    return m.group(1) + "::" + "::".join(full) + m.group(3) if named else sp


def _drop_top_qualifiers(t: "C.Type", sp: str) -> str:
    """``sp`` without the top-level const and volatile of ``t``: a temp is a fresh object. On a
    pointer they follow the last `*` (`const float *const` keeps its pointee's const)."""
    c, v = t.is_const_qualified(), t.is_volatile_qualified()
    if not (c or v):
        return sp
    m = re.search(r"\*((?:\s*\b(?:const|volatile)\b)+)\s*$", sp)
    if m:
        return sp[:m.start(1)].rstrip()
    for _ in range(2):
        sp = sp.removeprefix("const ") if c else sp
        sp = sp.removeprefix("volatile ") if v else sp
    return sp


_INTEGER_SPELLING = re.compile(r"(?:0x([0-9a-f]+)|0b([01]+)|([0-9]+))[ulz]*")
_FLOAT_SUFFIX = re.compile(r"(?:bf16|f16|f32|f64|f128|[fl])$")


def _literal_may_be_zero(text: str) -> bool:
    """May the literal the source spells as ``text`` be zero? An integer or floating pp-number is
    read by its value. Any other spelling (a macro that expands to the literal, a character or a
    boolean literal) is not read, so it may."""
    t = text.strip().replace("'", "").lower()
    if not re.match(r"\.?[0-9]", t):
        return True
    m = _INTEGER_SPELLING.fullmatch(t)
    if m:
        return not next(g for g in m.groups() if g is not None).strip("0")
    body = _FLOAT_SUFFIX.sub("", t)
    try:
        return (float.fromhex(body) if body.startswith("0x") else float(body)) == 0.0
    except (ValueError, OverflowError):          # a long double's 0x1p16000L overflows a float
        return True


def _leaves_out_body(fn: "C.Cursor") -> bool:
    """Is the undefined function ``fn`` a template's instance whose template has a body, so that
    nvcc may inline one the parse did not make? A template that is only declared, as the shim
    declares the toolkit's, has none."""
    template = C.conf.lib.clang_getSpecializedCursorTemplate(fn)
    return template is not None and template.get_definition() is not None


def _masked_code(tu, f, src: bytes) -> bytes:
    """``src`` with comments and literals blanked (Splitter._code_src). Every inline-helper probe
    builds its own Splitter, so the result is kept with the file's shared lex (_lex_file)."""
    lex = _lex_file(tu, f, src)
    if lex.masked is None:
        b = bytearray(src)
        # a lex failure leaves the rest unmasked: the scan below just poisons more
        for lo, hi in lex.blanks:
            lo, hi = max(0, lo), min(len(b), hi)
            b[lo:hi] = re.sub(rb"[^\n\r]", b" ", bytes(b[lo:hi]))
        lex.masked = bytes(b)
    return lex.masked


class Splitter:
    def __init__(self, src: bytes, source_path: str, prefix: str = "t",
                 split_store_index: bool = True,
                 split_builtin_reads: bool = False,
                 escaped_locals: Optional[set] = None,
                 macro_uses=None, lay_out_asm: bool = False):
        self.src = src  # raw bytes; libclang reports byte offsets
        self.source_path = source_path
        self.prefix = prefix          # collision-checked by the caller
        # Lay out each asm statement one template line and one operand per line (_make_asm). The
        # split paths turn it on except where the emitter keeps lines: a keep_lines twin joins a
        # statement's emits on one line, and a line-sensitive file (split_emit.is_line_sensitive)
        # would get #line directives inside the statement, which move a __LINE__ operand.
        self.lay_out_asm = lay_out_asm
        # Split the index of a store-target lvalue (`a[idx_t] = v`): verified SASS-identical
        # corpus-wide (docs/FINDINGS.md); a flag so a divergence can turn it off.
        self.split_store_index = split_store_index
        # Experiment (docs/FINDINGS.md): each CUDA builtin register read on its own line. Must
        # stay off by default: llm.c layernorm_backward.cu kernels 3-7 diverge in every config.
        self.split_builtin_reads = split_builtin_reads
        # Decl keys of locals whose reads may not reorder; None = no info, so the order
        # hoist keeps firing.
        self.escaped_locals = escaped_locals
        # The escape answers the statement being transformed read, for the transform bank
        # (split_emit.seed_xf_cache): another function, or another occurrence of the same
        # header, joins the union too, so an answer can change while this function does not.
        self.esc_reads: Optional[list] = None
        # Macro use ranges in this file ({start: end}), or a callable returning them,
        # resolved on first need because the TU walk behind it is large.
        self._macro_uses = macro_uses
        # Reached through a weak reference: a probe holding the bound method would make every
        # Splitter a reference cycle, which keeps its translation unit alive until a gc pass,
        # and the next build's reparse gate would pay a full collection first.
        _index = weakref.WeakMethod(self._macro_index)
        self._macro_hides_constexpr = constexpr_macro_probe(lambda: _index()())
        # Macro use ranges already emitted as a leaf by the current statement: two siblings
        # can carry the same expansion range, and emitting it twice would duplicate its
        # side effects. Reset per statement.
        self._macro_claimed: set = set()
        self._fx: dict = {}       # _effects' answers for the current statement
        self._ops: dict = {}      # _op_between's answers, by node
        self._exposed: dict = {}  # _exposes_register_address's answers for the current statement
        # a kernel's pointer parameter (by its declaration's file and offset) -> its body may write it
        self._param_writes: dict = {}
        self._rp_cache: dict = {}
        # (realpath, decl offset) -> no unseen storage qualifier before the name
        self._decl_prefix: dict = {}
        self._code: Optional[bytes] = None   # src with comments/literals blank
        # record definition -> copies with no observable effect
        self._copyable: dict = {}
        self._ctr = 0
        self.notes: List[str] = []
        # extent bounds of the statement being transformed; tr() rejects sub-nodes outside them
        self._lo = 0
        self._hi = len(src)

    def _rhs_may_write(self, rhs: "C.Cursor") -> bool:
        """Any assignment, ``++``/``--`` or unknown node in the RHS. Calls are allowed: a
        local whose address never escaped cannot be written by a callee."""
        try:
            for n in rhs.walk_preorder():
                k = safe_kind(n)
                if not k or k == "COMPOUND_ASSIGNMENT_OPERATOR":
                    return True
                if k == "BINARY_OPERATOR" \
                        and self._op_between(n) not in _NONWRITING_BINOPS:
                    return True        # `=`, or unreadable (`#define SET(v,n) ((v) = (n))`)
                if k == "UNARY_OPERATOR":
                    ops = _unary_spelling(n, self.src)   # None: a macro-hidden one may be ++
                    if ops is None or "++" in ops or "--" in ops:
                        return True
        except Exception:
            return True
        return False

    def _reorder_safe_local(self, ul: "C.Cursor", rhs: "C.Cursor") -> bool:
        """Skip a read-order hoist only for a nonvolatile, never-escaping automatic local
        the RHS cannot change."""
        try:
            d = ul.referenced if safe_kind(ul) == "DECL_REF_EXPR" else None
            d = d.canonical if d is not None else None
            dk = safe_kind(d) if d is not None else ""
            if self.escaped_locals is None or dk not in ("VAR_DECL", "PARM_DECL") \
                    or _volatile(d) or d.location.file is None \
                    or d.type.get_canonical().kind.name in ("LVALUEREFERENCE", "RVALUEREFERENCE"):
                return False
            rp = _realpath_cached(d.location.file.name, self._rp_cache)
            if rp != _realpath_cached(self.source_path, self._rp_cache):
                return False
            # file/class scope, an unseen qualifier, a storage class or (cuda parse) __shared__
            if dk == "VAR_DECL" and (
                    safe_kind(d.semantic_parent) not in FUNC_KINDS
                    or not self._plain_decl_prefix(d, rp)
                    or d.storage_class.name not in ("NONE", "AUTO", "REGISTER")
                    or any(not safe_kind(ch) or safe_kind(ch) in _VAR_ATTR_KINDS
                           for ch in d.get_children())):
                return False
            k = (rp, d.location.offset)
            esc = k in self.escaped_locals
            if self.esc_reads is not None:
                self.esc_reads.append((k, esc))
            return not esc and not self._rhs_may_write(rhs)
        except Exception:
            return False

    def _plain_decl_prefix(self, d: "C.Cursor", rp: str) -> bool:
        """No unseen storage qualifier in the declaration prefix (clang does not expose every
        source qualifier); uncertainty refuses."""
        key = (rp, d.location.offset)
        hit = self._decl_prefix.get(key)
        if hit is None:
            self._decl_prefix[key] = hit = self._scan_decl_prefix(d)
        return hit

    def _code_src(self, tu, f) -> bytes:
        """``self.src`` with comments and literals blanked, offsets preserved, so a `;` inside
        either cannot pass for a statement boundary. Lexed by clang, once per file."""
        if self._code is None:
            self._code = _masked_code(tu, f, self.src)
        return self._code

    def _scan_decl_prefix(self, d: "C.Cursor") -> bool:
        try:
            loc = d.location
            e = d.extent
            code = self._code_src(d.translation_unit, loc.file)
            # Only real statement boundaries: a qualifier macro with an argument
            # (`#define SMEM_ALIGNED(n) __align__(n) __shared__`) would hide behind its own `)`.
            lo = max(code.rfind(ch, 0, min(e.start.offset, loc.offset)) + 1 for ch in (b";", b"{", b"}"))
            # Up to the initializer: a qualifier can hide before the type, between type and
            # name, or after the name.
            hi = min([len(code)] + [s for s in (ch.extent.start.offset for ch in d.get_children())
                                    if s > loc.offset])
            for b in (b";", b",", b"=", b"{", b"(", b")"):
                p = code.find(b, loc.offset)   # else the declarator's end, not d.extent.end:
                if p != -1:                    # a qualifier expanding to nothing is outside it
                    hi = min(hi, p)
            hi = max(hi, loc.offset)
            words = set(re.findall(r"[A-Za-z_]\w*", d.type.spelling or ""))
            words.add(d.spelling or "")
            for tok in _tokens_between(d.translation_unit, loc.file, lo, hi):
                if tok.kind == C.TokenKind.IDENTIFIER \
                        and tok.spelling not in words:
                    return False       # a macro, or a sibling declarator (its qualifiers are ours)
            return True
        except Exception:
            return False

    def text(self, n: "C.Cursor") -> str:
        e = n.extent
        return self.src[e.start.offset:e.end.offset].decode("utf-8", "replace")

    def _newtmp(self) -> str:
        t = f"{self.prefix}{self._ctr}"
        self._ctr += 1
        return t

    def _temp(self, emits: List[_Emit], dt: str, expr: str, op: str, node: "C.Cursor",
              op_range: Optional[Tuple[int, int]] = None, dtype: Optional[str] = None,
              comment: Optional[str] = None, **flags) -> Tuple[List[_Emit], str]:
        """Mint a temp: append ``dt t = expr;`` and its Part (``dtype``: ``dt``, "" for auto)
        -> ``(emits, t)``. Left unprobed: a value computed from the address of an object the
        compiler may keep in registers (_exposes_register_address: ``&w[1]`` of a local array,
        ``reinterpret_cast<uintptr_t>(&w[0])``, a helper's pointer parameter), since the probe
        would make that address escape, so the object would live in memory in the traced build
        alone and a product stored there and read back would no longer fuse into its add; and a
        record or vector with a floating-point or pointer member (_held:
        ``make_float2(a * b, c)``, ``float4 r = regs[k]``), whose copy may carry a product or such
        an address."""
        t = self._newtmp()
        part = self._mk_part(op, t, node, op_range, **flags,
                             dtype=("" if dt == "auto" else dt) if dtype is None else dtype)
        emits.append(_Emit(f"{dt} {t} = {expr};", part, comment=comment))
        if self._exposes_register_address(node) or self._record_held(node):
            emits[-1].no_probe = True
        return emits, t

    @staticmethod
    def _short(text: str, n: int = 48) -> str:
        """Whitespace-collapsed, truncated source text for a scaffold comment."""
        s = " ".join(text.split())
        return s if len(s) <= n else s[:n - 1] + "…"

    def _decl_type(self, node: "C.Cursor") -> str:
        """Declared type for a temp holding ``node``'s value."""
        try:
            t = node.type
            sp = _qualify_scoped_alias(t, t.spelling)
            # arrays decay under `auto` ("float[16]" is invalid); function/reference/dependent
            # types also go to auto
            if (not sp) or any(c in sp for c in "(&[") or "type-parameter" in sp \
                    or sp in ("auto", "<dependent type>"):
                return "auto"
            if "__restrict" in sp or "restrict" in sp.split() \
                    or "__restrict" in t.get_canonical().spelling:     # behind a typedef too
                # A temp is a fresh object: copying `__restrict` onto it promises something
                # the source never did. Measured: dsv4's `const __nv_bfloat16* xe = (i==0) ? x
                # : wv_prev` diverged with the qualifier and is identical without it.
                return "auto"
            return _drop_top_qualifiers(t, sp) or "auto"
        except Exception:
            return "auto"

    def _call_temp_type(self, node: "C.Cursor") -> str:
        """The declared call-result type (references and overload ABI kept); unknown or
        builtin-header callees get ``auto``."""
        try:
            ref = node.referenced
            f = ref.location.file if ref is not None else None
            base = os.path.basename(f.name) if f is not None else ""
        except Exception:
            base = ""
        if not base or base.startswith("__clang_cuda_"):
            return "auto"
        return self._decl_type(node)

    def _op_between(self, n: "C.Cursor") -> str:
        """The operator token between a binary node's operands, read once per node (the order
        barrier asks again of nodes the walk already read)."""
        e = n.extent
        key = (n.hash, e.start.offset, e.end.offset)
        op = self._ops.get(key)
        if op is None:
            op = self._ops[key] = self._read_op_between(n)
        return op

    def _read_op_between(self, n: "C.Cursor") -> str:
        ch = _children(n)
        if len(ch) < 2:
            return ""
        lhs_end = ch[0].extent.end.offset
        rhs_start = ch[-1].extent.start.offset
        for tok in n.get_tokens():
            s = tok.extent.start.offset
            if lhs_end <= s < rhs_start and tok.kind == C.TokenKind.PUNCTUATION:
                # only a real operator spelling: the gap can also hold a preprocessor `#`
                return tok.spelling if tok.spelling in _BINOP_SPELLINGS else ""
        # No punctuation between the operands: the operator is behind a macro
        # (`#define ADDEQ +=`), whose name re-expands to it. Anything else is not an operator.
        raw = self.src[lhs_end:rhs_start].decode("utf-8", "replace").strip()
        return raw if raw in _BINOP_SPELLINGS or re.fullmatch(r"[A-Za-z_]\w*", raw) else ""

    def _mk_part(self, op: str, temp: str, node: "C.Cursor",
                 op_range: Optional[Tuple[int, int]] = None, **flags) -> Part:
        """``node``'s Part; ``flags`` are Part's optional fields (dtype, arith, ...)."""
        e = node.extent
        return Part(
            out_line=0, op=op, temp=temp,
            start_off=e.start.offset, end_off=e.end.offset,
            start_line=e.start.line, start_col=e.start.column,
            end_line=e.end.line, end_col=e.end.column,
            text=self.text(node),
            op_start_off=(op_range[0] if op_range else e.start.offset),
            op_end_off=(op_range[1] if op_range else e.end.offset), **flags)

    def _span_part(self, op: str, a: int, b: int) -> Part:
        """The Part of source bytes ``[a, b)`` that no clang node spans (a line of an asm
        template, one asm operand); lines and columns as clang counts them (1-based bytes)."""
        def line_col(off: int) -> Tuple[int, int]:
            return self.src.count(b"\n", 0, off) + 1, off - (self.src.rfind(b"\n", 0, off) + 1) + 1
        (l0, c0), (l1, c1) = line_col(a), line_col(b)
        return Part(out_line=0, op=op, temp="", start_off=a, end_off=b, start_line=l0,
                    start_col=c0, end_line=l1, end_col=c1,
                    text=self.src[a:b].decode("utf-8", "replace"), op_start_off=a, op_end_off=b)

    def _dtype_of(self, node: "C.Cursor") -> str:
        """Part.dtype: the exactly known type, else "" (never guessed)."""
        dt = self._decl_type(node)
        return "" if dt == "auto" else dt

    def _value_temp_ok(self, node: "C.Cursor") -> bool:
        try:
            return _is_scalar(node) or _record_value_copyable(node.type, self._copyable)
        except Exception:
            return False

    def _temp_decl_for(self, node: "C.Cursor") -> str:
        return self._decl_type(node) if _is_scalar(node) else "auto"

    def _is_constexpr_decl(self, node: "C.Cursor", init_start: int) -> bool:
        """``constexpr`` / ``constinit`` / ``consteval`` before the initializer?"""
        try:
            head = itertools.takewhile(lambda t: t.extent.start.offset < init_start,
                                       node.get_tokens())
            return any(t.kind == C.TokenKind.KEYWORD
                       and t.spelling in ("constexpr", "constinit", "consteval") for t in head)
        except Exception:
            return False

    def _is_pure(self, node: "C.Cursor") -> bool:
        """Exact purity whitelist for hoisting a ``&&``/``||`` RHS: literals, non-volatile
        decl-ref/member/array reads, unary/binary arithmetic and comparisons. No calls,
        writes, deref, casts or ternaries. Every use is also gated by the SASS verifier."""
        node = _strip_parens(node)
        k = safe_kind(node) if node is not None else ""
        if k in _PURE_LITERAL_KINDS:
            return True
        if not k or _volatile(node):
            return False
        if k == "DECL_REF_EXPR":
            return True
        if k not in ("MEMBER_REF_EXPR", "ARRAY_SUBSCRIPT_EXPR", "UNARY_OPERATOR", "BINARY_OPERATOR"):
            return False
        ch = _children(node)
        if k == "UNARY_OPERATOR":
            pre, post = _unary_ops(node, self.src)
            shape = len(ch) == 1 and not post and pre in _PURE_UNOPS
        elif k == "BINARY_OPERATOR":
            shape = len(ch) == 2 and self._op_between(node) in _PURE_BINOPS
        else:
            shape = len(ch) == (1 if k == "MEMBER_REF_EXPR" else 2)
        return shape and all(self._is_pure(c) for c in ch)

    def _keeps_order(self, lhs: "C.Cursor", emits: List[_Emit], rhs: "C.Cursor") -> bool:
        """The order barrier of a _SEQUENCED_OPS binary: may nothing of ``rhs`` be hoisted above
        what ``lhs`` leaves inline beside its hoisted ``emits``? Yes when that writes or runs code
        (C++17 runs the left operand first: ``(x = 2) << f(x)``), or reads a volatile and ``rhs``
        writes or runs code. Reads, arithmetic, casts, constructions, sizeof and ?: move as they
        always did, as does everything around an unsequenced operator."""
        named = {(x.part.start_off, x.part.end_off) for x in emits if x.part is not None and x.part.temp}
        fx = self._effects(lhs, named)
        return bool(fx & _WRITES or fx & _VOLATILE and self._effects(rhs, ()) & _WRITES)

    def _effects(self, n: "C.Cursor", named) -> int:
        """What evaluating ``n`` inline may do that an operand hoisted above it could reorder:
        ``_WRITES`` (an assignment, ``++``/``--``, a call that runs code, new/delete/throw, or an
        operator the source hides) and ``_VOLATILE`` (a volatile access). A node a temp holds
        (``named`` spans) does nothing. Memoized per statement: a left-nested chain asks again of
        every prefix."""
        e = n.extent
        span = (e.start.offset, e.end.offset)
        if span in named:
            return 0
        k = safe_kind(n)
        key = (n.hash, span, k, bool(named))
        got = self._fx.get(key)
        if got is None:
            ch = _children(n)
            if not k or k in ("COMPOUND_ASSIGNMENT_OPERATOR", "CXX_NEW_EXPR", "CXX_DELETE_EXPR",
                              "CXX_THROW_EXPR"):
                got = _WRITES
            elif k == "BINARY_OPERATOR":
                kind = _op_kind(n, "Binary")
                w = (kind in _WRITING_OP_KINDS["Binary"] if kind
                     else self._op_between(n) not in _NONWRITING_BINOPS)
                got = _WRITES if w else 0
            elif k == "UNARY_OPERATOR":
                kind = _op_kind(n, "Unary")
                if kind:
                    w = kind in _WRITING_OP_KINDS["Unary"]
                else:
                    ops = _unary_spelling(n, self.src)   # None: a macro-hidden one may be ++
                    w = ops is None or "++" in ops or "--" in ops
                got = _WRITES if w else 0
            elif k in ("CXX_UNARY_EXPR", "CXX_TYPEID_EXPR"):
                got, ch = 0, []          # sizeof, alignof, typeid: an unevaluated operand
            else:
                got = _WRITES if k == "CALL_EXPR" and self._runs_code(n, ch) else 0
            if k in ("DECL_REF_EXPR", "MEMBER_REF_EXPR", "ARRAY_SUBSCRIPT_EXPR", "UNARY_OPERATOR") \
                    and _volatile(n) and _canonical_kind(n) not in _ARRAY_TYPE_KINDS:
                got |= _VOLATILE         # (naming a volatile array reads none of it)
            for c in ch:
                got |= self._effects(c, named)
            self._fx[key] = got
        return got

    def _rhs_unless(self, rhs: "C.Cursor", barrier: bool) -> Tuple[List[_Emit], str]:
        """``tr(rhs)``; under the order ``barrier`` a lowering that hoists anything is undone
        (temp numbers, macro claims), and ``rhs`` stays whole, as when nothing could be hoisted."""
        if not barrier:
            return self.tr(rhs, False)
        ctr, claimed, n_fx = self._ctr, set(self._macro_claimed), len(self._fx)
        e2, rt = self.tr(rhs, False)
        if not e2:
            return e2, rt
        self._ctr, self._macro_claimed = ctr, claimed
        self._forget_effects_since(n_fx)
        return [], _paren_operand(self.text(rhs))

    def _forget_effects_since(self, n: int) -> None:
        """Drop the _effects answers added after the first ``n``: a lowering just undone or dropped
        may have counted its temps as named. Older answers stand (a key is never rewritten)."""
        for key in list(itertools.islice(reversed(self._fx), len(self._fx) - n)):
            del self._fx[key]

    def _runs_code(self, node: "C.Cursor", ch: list) -> bool:
        """Is this CALL_EXPR a call of code that may do anything: a function, a functor, a writing
        or allocating operator? A construction (``T(0)``, ``T{0}``, a constructor) and a reading
        operator are not."""
        sp = node.spelling or ""
        if sp.startswith("operator") and not (sp[8:9].isalnum() or sp[8:9] == "_"):
            op = sp[8:].strip()            # operator+, operator int; not operatorRead
            return op in _CALLING_OPS or not op[:1].isalpha() and op not in _NONWRITING_OPS
        uo = self._unresolved_op(node, ch)
        if uo is not None:
            return uo[0] not in _NONWRITING_OPS
        try:
            ref = node.referenced
        except Exception:
            ref = None
        return bool(ch) and _kind_is_expression(ch[0]) and not (
            ref is not None and safe_kind(ref) == "CONSTRUCTOR")

    # Instrument-only condition-operand / increment probes (docs/DESIGN.md "Instrument-mode
    # condition probes"): they attach to atomic emits only, so the verified split is untouched.

    _PROBE_SCALARS = _SCALAR_KINDS - {"POINTER", "NULLPTR"}

    def _probe_scalar_ok(self, node: "C.Cursor") -> bool:
        """An arithmetic/bool/enum scalar (pointers carry addresses, not data)."""
        return _canonical_kind(node) in self._PROBE_SCALARS

    def _cond_operand_probes(self, cond: "C.Cursor", base: int, hi: int) -> List[_Probe]:
        out: List[_Probe] = []

        def add(n: "C.Cursor", load: bool = False, dtype: Optional[str] = None) -> None:
            e = n.extent
            out.append(_Probe(e.start.offset - base, e.end.offset - base, self._mk_part(
                "", "", n, load=load, probe="operand",
                dtype=self._dtype_of(n) if dtype is None else dtype)))

        def walk(n: "C.Cursor", lv: bool, summed: bool = False) -> None:
            """Probe ``n``'s operands, then ``n`` itself when it is a wrappable scalar read
            (``lv``: ``n`` is written or has its address taken). ``summed``: ``n``'s value is an
            operand of an add or subtract, or reaches one through a multiply, a dividend, a
            negation, a cast, a ternary's arm or the value of ``=`` or ``,``, so a read that may
            hold a product is not probed: the probe would be a second use of it, and nvcc could
            no longer fuse it into that add."""
            n = _strip_parens(n)
            k = safe_kind(n) if n is not None else ""
            if not k or not (base <= n.extent.start.offset < n.extent.end.offset <= hi):
                return                       # unknown kind, or a macro-broken extent
            # builtin register reads match by text: the cuda parse exposes threadIdx.x as a
            # pseudo-object property read with unusable kind/type
            if _BUILTIN_VAR_READ.match(self.text(n).strip()):
                if not lv:
                    add(n, dtype="unsigned int")
                return
            ch = _children(n)
            probe = load = False
            if k in ("DECL_REF_EXPR", "MEMBER_REF_EXPR"):
                probe = True
            elif k == "ARRAY_SUBSCRIPT_EXPR" and len(ch) == 2:
                walk(ch[0], lv)               # base: a pointer, never probed
                walk(ch[1], False)
                probe = load = True
            elif k == "UNARY_OPERATOR" and ch:
                pre, post = _unary_ops(n, self.src)
                incdec = "++" in (pre, post) or "--" in (pre, post)
                # a written or address-of operand is not wrappable; a ++/-- result is an rvalue
                walk(ch[0], incdec or pre == "&", summed and pre in ("-", "+") and not post)
                probe, load = incdec or pre == "*", not incdec and pre == "*"
            elif k in ("BINARY_OPERATOR", "COMPOUND_ASSIGNMENT_OPERATOR") and len(ch) == 2:
                op = self._binop(n)
                sums = op in ("+", "-", "+=", "-=")
                compound = k == "COMPOUND_ASSIGNMENT_OPERATOR"
                # in a sum, a factor, a dividend and the value of `=` or `,` may still be the
                # sum's product: nvcc drops `* 1.0f` and `/ 1.0f`, so in `r * 1.0f + c` it fuses
                # r's a * b into the add, which a probe of r would stop
                left = summed and op in ("*", "/")
                right = summed and op in ("*", "=", ",")
                walk(ch[0], compound or op == "=", (sums and not compound) or left)
                walk(ch[1], False, sums or right)
            elif k == "CONDITIONAL_OPERATOR":
                for c in ch:
                    walk(c, False, summed)    # in-place wrap fires only when taken
            elif k in _CAST_KINDS and ch:
                walk(ch[-1], lv, summed)      # ref-cast lvalue-ness propagates
            if probe and not lv and self._probe_scalar_ok(n) \
                    and not (summed and self._may_be_product(n)):
                add(n, load=load)
        try:
            walk(cond, False)
        finally:
            # a recursive closure is a reference cycle: left alone it keeps this Splitter, its
            # cursors and their translation unit alive until a gc pass, so the next build's
            # reparse gate pays a full collection first
            walk = None
        return out

    def _incr_probe(self, node: "C.Cursor", base: int, hi: int) -> Optional[_Probe]:
        """Probe the updated variable of a for-increment clause (``k++`` -> ``(k++,
        __lis_probe(id, k))``). Only single updates of a pure scalar lvalue."""
        n = _strip_parens(node)
        k = safe_kind(n) if n is not None else ""
        var, op = None, ""
        if k == "UNARY_OPERATOR":
            pre, post = _unary_ops(n, self.src)
            if "++" in (pre, post) or "--" in (pre, post):
                ch = _children(n)
                var, op = (ch[0] if ch else None), (pre or post)
        elif k == "COMPOUND_ASSIGNMENT_OPERATOR" or (k == "BINARY_OPERATOR"
                                                     and self._binop(n) == "="):
            ch = _children(n)
            if len(ch) == 2:
                var, op = ch[0], self._op_between(n)
        uv = _strip_parens(var) if var is not None else None
        if uv is None or not (base <= uv.extent.start.offset < uv.extent.end.offset <= hi) \
                or not (self._is_pure(uv) and self._probe_scalar_ok(uv)):
            return None
        if k != "UNARY_OPERATOR" and self._store_may_hold_product(n):
            return None                  # the updated variable may be a product (_probe_product)
        return _Probe(0, 0, self._mk_part(op, "", uv, dtype=self._dtype_of(uv), probe="incr"),
                      mode="incr")

    def _conditional_spans(self, cond: "C.Cursor") -> List[Tuple[int, int]]:
        """Spans of ``cond`` not evaluated on every check (``&&``/``||`` right operands,
        ``?:`` arms)."""
        spans: List[Tuple[int, int]] = []

        def walk(n: "C.Cursor") -> None:
            k = safe_kind(n)
            ch = _children(n)
            if (k == "BINARY_OPERATOR" and len(ch) == 2 and self._op_between(n) in ("&&", "||")
                    or k == "CONDITIONAL_OPERATOR" and len(ch) == 3):
                spans.extend((c.extent.start.offset, c.extent.end.offset) for c in ch[1:])
                walk(ch[0])
                return
            for c in ch:
                walk(c)
        try:
            walk(cond)
        finally:
            walk = None             # break the recursive closure's cycle (_cond_operand_probes)
        return spans

    def _cond_operand_covers(self, cond: Optional["C.Cursor"], var_text: str) -> bool:
        """Does the same loop's condition probe ``var_text`` on every check, including the
        exit check the increment never reaches? Then the incr probe is redundant."""
        if cond is None:
            return False
        want = " ".join(var_text.split())
        spans = self._conditional_spans(cond)
        probes = self._cond_operand_probes(cond, cond.extent.start.offset, self._stmt_end(cond))
        return any(" ".join(p.part.text.split()) == want
                   and not any(a <= p.part.start_off and p.part.end_off <= b for a, b in spans)
                   for p in probes)

    def _store_probe_ok(self, node: "C.Cursor") -> bool:
        """May a store be wrapped whole in ``__lis_probe`` to log the stored value? The probe
        re-reads a non-volatile scalar lvalue once. Not when the store reads the address of an
        object that may live in registers (_exposes_register_address)."""
        return (not _volatile(node) and self._probe_scalar_ok(node)
                and not self._exposes_register_address(node))

    def _macro_index(self) -> dict:
        mu = self._macro_uses
        if callable(mu):
            try:
                mu = mu()
            except Exception:
                mu = None
        if not isinstance(mu, dict) or "uses" not in mu:
            mu = {"uses": {}, "cursors": {}}
        self._macro_uses = mu
        return mu

    def _macro_use_end(self, loc: int) -> Optional[int]:
        """The end of the macro use at ``loc`` when the whole use lies in the statement."""
        end = self._macro_index()["uses"].get(loc)
        return end if end is not None and self._lo <= loc < end <= self._hi else None

    def _spans_directive(self, node: "C.Cursor", a: int, b: int) -> bool:
        """:func:`_crosses_directive` over ``[a, b)`` with comments and literals blanked."""
        if not (0 <= a < b <= len(self.src)) or self.src.find(b"#", a, b) < 0:
            return False
        try:
            code = self._code_src(node.translation_unit, node.extent.start.file)
        except Exception:
            code = self.src
        return _crosses_directive(code, a, b)

    def _macro_leaf_claim(self, node: "C.Cursor",
                          outer: "C.Cursor") -> Optional[Tuple[int, int]]:
        """The whole macro invocation when ``node`` came entirely out of one, else None."""
        try:
            e = node.extent
            a, b = e.start.offset, e.end.offset
        except Exception:
            return None
        if a < b:
            end = self._macro_use_end(a)
            # None: a real range that is not one whole use
            return (a, end) if end is not None and b <= end else None
        # Degenerate extent: every token came from the #define, collapsed onto the use.
        if outer is not node:
            # tr() descended through a transparent wrapper, which carries the invocation's
            # own range.
            try:
                oe = outer.extent
                oa, ob = oe.start.offset, oe.end.offset
            except Exception:
                oa = ob = -1
            if self._lo <= oa < ob <= self._hi:
                return (oa, ob)
        try:
            loc = node.location.offset
        except Exception:
            return None
        end = self._macro_use_end(loc)
        return None if end is None else (loc, end)

    def _macro_use_text(self, loc: int) -> Optional[str]:
        """The entire macro invocation at ``loc`` with its written arguments. A collapsed
        expansion is never evaluated twice."""
        end = self._macro_use_end(loc)
        if end is not None:
            return self.src[loc:end].decode("utf-8", "replace")
        m = re.match(rb"[A-Za-z_]\w*", self.src[loc:self._hi])
        # not a name, or a function-like use with no record to bound it
        if not m or _CALL_PAREN_RE.match(self.src, loc + m.end(), self._hi + 1):
            return None
        return self.src[loc:loc + m.end()].decode("utf-8", "replace")

    def _is_own_temp(self, text: str) -> bool:
        """A temp minted by the current statement's split (_pick_prefix guarantees no source
        identifier matches the pattern)."""
        return re.fullmatch(rf"{re.escape(self.prefix)}\d+", text) is not None

    # tr returns (emitted lines, result text): a temp name or a leaf.
    def tr(self, node: "C.Cursor", need_lvalue: bool) -> Tuple[List[_Emit], str]:
        outer = node
        node = _unwrap(node)
        k = safe_kind(node)
        if not k:
            raise UnknownNodeKind(
                f"cursor kind unknown to python bindings at line "
                f"{node.extent.start.line}")
        e = node.extent
        # A node out of one macro use is a leaf, except in an lvalue position: `STORE(p, v);`
        # is a whole statement behind a macro, and would emit `STORE(...) = t;`.
        if not need_lvalue:
            claim = self._macro_leaf_claim(node, outer)
            if claim is not None:
                lo, hi = claim
                if (lo, hi) in self._macro_claimed:
                    # A second node claims the same expansion, so the use merely covers
                    # it: `add3(TWO_ARGS(x++), x*3)` became a five-argument call that
                    # incremented x four times.
                    raise UnreliableExtent(
                        f"macro use [{lo}:{hi}] covers more than one "
                        "sub-expression of this statement")
                self._macro_claimed.add((lo, hi))
                return [], self.src[lo:hi].decode("utf-8", "replace")
        if not (self._lo <= e.start.offset < e.end.offset <= self._hi):
            # The extent escapes the statement (macro expansion). If the use location is
            # inside, the subtree came from one macro use there: keep it as a leaf.
            if not need_lvalue:
                try:
                    loc = node.location.offset
                except Exception:
                    loc = -1
                if self._lo <= loc < self._hi:
                    txt = self._macro_use_text(loc)
                    if txt:
                        return [], txt
            raise UnreliableExtent(
                f"sub-expression extent [{e.start.offset}:{e.end.offset}] escapes "
                f"statement [{self._lo}:{self._hi}] (macro expansion?)")
        # Experiment flag: a builtin register read gets its own temp at first use, so S2R
        # order is preserved. Text-matched since the cuda parse exposes these as
        # pseudo-object reads with unusable kind/type.
        if self.split_builtin_reads and not need_lvalue:
            txt = self.text(node).strip()
            if _BUILTIN_VAR_READ.match(txt):
                return self._temp([], "unsigned int", txt, txt, node, fwd=True)
        # A braced-init-list is not an expression: parenthesizing it gives ill-formed code
        # (`f(({1, 2}))`), and it only appears where braces are already legal.
        if k in _LEAF_KINDS or k == "INIT_LIST_EXPR":
            return [], self.text(node)
        # No safe value temp for a non-scalar rvalue: leave it inline, parenthesized.
        if not need_lvalue and not _is_scalar(node) and k not in (
                "ARRAY_SUBSCRIPT_EXPR", "CALL_EXPR"):
            if k == "BINARY_OPERATOR":
                # Compose-only: a binary node with an unresolvable result type still splits
                # its operands, else one unresolvable leaf discards every inner split.
                op = self._op_between(node)
                ch = _children(node)
                if (len(ch) >= 2 and op and op not in ("=", ",", "&&", "||")):
                    le, lt = self.tr(ch[0], False)
                    # The order barrier on what the left operand leaves inline (a dependent one
                    # stays inline, so _ordered_pair's leaf rule would stop every pure hoist).
                    re_, rt = self._rhs_unless(ch[-1], self._sequenced(node, op)
                                               and self._keeps_order(ch[0], le, ch[-1]))
                    if le or re_:
                        return le + re_, f"({lt} {op} {rt})"
            if k == "CSTYLE_CAST_EXPR":
                # Cast to an unresolvable or non-scalar type: the operand still splits;
                # implicit-conversion wrappers are descended.
                ch = _children(node)
                tref = next((c for c in ch if safe_kind(c) == "TYPE_REF"), None)
                opnd = ch[-1] if ch else None
                for _ in range(4):
                    if opnd is None:
                        break
                    oe = opnd.extent
                    if not (self._lo <= oe.start.offset < oe.end.offset <= self._hi):
                        break
                    e0, t0 = self.tr(opnd, False)
                    if e0:
                        if oe.start.offset > e.start.offset:
                            pre = self.src[e.start.offset:oe.start.offset] \
                                .decode("utf-8", "replace")
                        elif tref is not None:
                            pre = "(" + self.text(tref) + ")"
                        else:
                            break          # cast prefix unreconstructable
                        return e0, pre + "(" + t0 + ")"
                    inner = [c for c in _children(opnd) if _kind_is_expression(c)]
                    if len(inner) != 1:
                        break
                    opnd = inner[0]
            return [], "(" + self.text(node) + ")"
        lower = self._TR_BY_KIND.get("CAST" if k in _CAST_KINDS else k)
        if lower is not None:
            return lower(self, node, need_lvalue)
        # Unknown kinds stay inline, parenthesized: a lower-precedence kind would re-parse
        # under the parent (`(a*2 ?: b+1) * 3` became `a*2 ?: b+1 * 3`).
        return [], _paren_operand(self.text(node))

    def _tr_binary(self, node, need_lvalue):
        op = self._op_between(node)
        ch = _children(node)
        if len(ch) < 2:
            return [], self.text(node)
        if not op:
            # both operands collapsed onto one macro expansion point: no operator to emit
            return [], _paren_operand(self.text(node))
        lhs, rhs = ch[0], ch[-1]
        op_range = (lhs.extent.end.offset, rhs.extent.start.offset)
        # `<type> t = lhs_t , rhs_t;` would re-parse as a second declarator
        if op in ("=", ",") or safe_kind(node) == "COMPOUND_ASSIGNMENT_OPERATOR":
            return [], "(" + self.text(node) + ")"
        if op in ("&&", "||"):
            emits, lt = self.tr(lhs, False)
            # The conditional lowering (`bool t = <lhs>; if (t) t = <rhs>;`) is only valid
            # for the built-in operator. Unwrap first: a contextual-bool wrapper reports
            # bool even for a class with an explicit operator bool.
            pure = (_is_scalar(node) and _is_scalar(_unwrap(lhs)) and _is_scalar(_unwrap(rhs))
                    and self._is_pure(rhs))
            e2, rt = self.tr(rhs, False) if pure else ([], f"({self.text(rhs)})")
            dt = self._decl_type(node)
            if not e2:
                # An impure RHS stays inline: evaluating it eagerly could change semantics.
                return self._temp(emits, dt, f"{lt} {op} {rt}", op, node, op_range)
            # A pure RHS may split, but plain hoisting diverges SASS
            # (tests/robustness/deep_nested.cu, sm_80/89/90), so lower to the ternary-like
            # conditional form that keeps short-circuit order.
            # When the LHS temp has the same type, it becomes the seed itself instead of
            # a copy (NVVM copy-propagated the copy anyway; verified SASS-identical).
            seed = emits[-1] if emits else None
            pdt = "" if dt == "auto" else dt
            if (seed is not None and seed.part is not None
                    and seed.part.temp == lt
                    and self._decl_type(_unwrap(lhs)) == dt):
                t = lt
                seed.comment = f"{self._short(self.text(lhs))}   [seed of {op}]"
                combine_part = self._mk_part(op, t, node, op_range, dtype=pdt)
            else:
                emits, t = self._temp(emits, dt, lt, op, node, op_range,
                                      comment=f"{self._short(self.text(lhs))} {op} ... : "
                                              "seeded with LHS; RHS checked below (short-circuit)")
                combine_part = self._mk_part(op, "", rhs, dtype=pdt)
            # the `if (t) {` line owns the short-circuit branch, `t = rhs_t;` the move
            emits.append(_Emit(
                f"if ({'!' if op == '||' else ''}{t}) {{",
                self._mk_part(op, "", rhs, cond=True),
                comment=f"{op} short-circuit: evaluate RHS only if LHS {'true' if op == '&&' else 'false'}"))
            self._arm(emits, e2, f"{t} = {rt};", combine_part, f"{self._short(self.text(node))} (result)")
            emits.append(_Emit("}", None))
            return emits, t
        e1, lt, e2, rt = self._ordered_pair(lhs, rhs, self._sequenced(node, op))
        # A hoisted RHS before an unhoisted LHS read would reorder S2R reads and register
        # assignment (diverged on sm_103a): hoist the leaf read first.
        if not e1 and e2:
            ul = _unwrap(lhs)
            # In the cuda parse threadIdx.x et al report "<pseudo-object type>", never
            # scalar, so an exact whitelist keeps their order hoist. A never-escaping
            # local the RHS cannot write needs no hoist (_reorder_safe_local): it would
            # only manufacture a zero-SASS line.
            builtin_var = _BUILTIN_VAR_READ.match(self.text(lhs).strip()) is not None
            if builtin_var or (safe_kind(ul) in ("DECL_REF_EXPR", "MEMBER_REF_EXPR")
                               and _is_scalar(lhs)
                               and not self._reorder_safe_local(ul, rhs)):
                dt = "unsigned int" if builtin_var else self._decl_type(lhs)
                e1, lt = self._temp([], dt, lt, lt, lhs, fwd=True,
                                    comment=f"{self._short(self.text(lhs))} (read kept before "
                                            f"{self._short(self.text(rhs))}: preserves "
                                            "evaluation order)")
                if not builtin_var and self._may_be_product(lhs):
                    e1[-1].no_probe = True       # the variable may hold a product (_may_be_product)
        emits, t = self._temp(e1 + e2, self._decl_type(node), f"{lt} {op} {rt}", op, node,
                              op_range, arith=op in _ARITH_BINOPS)
        if self._binop(node) == "*":             # a macro may spell the operator (#define TIMES *)
            self._probe_product(emits[-1], node, lhs, lt, rhs, rt)
        elif self._may_be_product(node):
            emits[-1].no_probe = True            # a division, or a sum with a zero (_may_be_product)
        return emits, t

    # ---- instrument mode: a probe never takes a product the compiler could still fuse ----------
    #
    # nvcc fuses a floating-point product into the add or subtract that consumes it, in the same
    # statement or a later one (one FFMA, one rounding), but only while the product has no other
    # use. A probe is a use, so a probe of such a product made the traced kernel round where the
    # plain build does not (``x += vx * DT`` in case study 01-01's step_soa became an FMUL and an
    # FADD, and x, y and z differed from the plain run). The rule is the simplest sound one: a
    # product's probe takes a correctly rounded copy (_probe_product) only when the copy cannot
    # be a second use of any product, and anything else that may be a product is left unprobed
    # (_may_be_product): a negation of one, a cast of one to its own type or between float and
    # double, any division, a sum with a zero the compiler drops, a double sum or difference of
    # one, a call's result, a read of anything
    # that may live in registers (a variable, a reference, a parameter, a local array element or
    # member, what a pointer that may point at a local reaches), a leaf added inside a condition,
    # and a product whose operand may be one. A statement whose split would change what it does
    # (a class temporary, a dependent type) is kept whole in instrument mode (make_xform). The
    # kernel's arithmetic is then the plain build's, and the trace shows a fused product rounded
    # once, as the C++ sub-expression means it, a value neither build holds (docs/HEADLESS.md
    # "Reading a CUDA trace").

    #: the operand types the copy may read: __lis_rn_mul_as has a float and a double overload, and
    #: a long double or a half-precision operand would make the call ambiguous or convert it
    _COPY_OPERAND_KINDS = frozenset((_SCALAR_KINDS - _FLOAT_KINDS - {"POINTER", "NULLPTR"})
                                    | {"FLOAT", "DOUBLE"})

    def _probe_product(self, em: _Emit, node, lhs, lt: str, rhs, rt: str) -> None:
        """What instrument mode probes for the product temp ``em`` (``lt * rt``, ``node``).

        A float or double product's probe takes ``__lis_rn_mul(lt, rt)`` (runtime/lis_probe.cuh:
        __fmul_rn, or an inline mul.rn.f64 that no LLVM pass folds back into a plain multiply),
        and the temp keeps the product with the source's uses alone. The copy reads its operands
        again, so it is taken only when neither operand may itself hold a product the compiler
        can still fuse (_may_be_product: ``w[0] * 1.0f + c``, where nvcc drops the multiply by one
        and fuses w[0]'s a * b into the add, which a second read of w[0] would stop) and both are
        float, double or integer values. In practice that is a product of literals, built-in
        variables, loads through a kernel's pointer parameter, sums and the toolkit's functions.
        An own temp, a literal the source spells as one, a builtin register read and a plain
        non-volatile read (_reread_safe) read the same the second time, and any other operand (an
        increment, a volatile read, a macro such as ``__COUNTER__``) is first evaluated once into
        a local of the product's type (``bind``), the left one with it whenever the right one is,
        unless it is the same whenever it is spelled (_same_when_spelled_again), so the operands
        still run left to right.

        Every other float or double product is left unprobed, and so is a dependent one (a
        template's ``a * b``) and one of a rarer floating type (long double, _Float16). An integer
        product is exact, so the probe takes the product itself, unless _temp leaves it unprobed
        (a value computed from a register address)."""
        kind = _canonical_kind(node)
        if kind in _SCALAR_KINDS and kind not in _FLOAT_KINDS:     # integer, bool, enum, pointer
            return
        ctype = _COPY_TYPES.get(kind)
        if ctype is None or _is_dependent(node) or not self._copy_may_read(lhs, rhs):
            em.no_probe = True
            return
        try:
            own = [self._is_own_temp(t) for t in (lt, rt)]
            safe = [o or self._reread_safe(n) for o, n in zip(own, (lhs, rhs))]
            fixed = [o or self._same_when_spelled_again(n) for o, n in zip(own, (lhs, rhs))]
        except Exception:                        # an unreadable operand is never read twice
            safe = fixed = [False, False]
        bind_rhs = not safe[1]
        bind_lhs = not safe[0] or (bind_rhs and not fixed[0])
        em.product = _RoundedCopy(lt, rt, ctype, (bind_lhs, bind_rhs))

    def _copy_may_read(self, *operands) -> bool:
        """May a product's copy read ``operands`` again: none may hold a product itself
        (_may_be_product) and each is a float, a double or an integer, as the multiply reads it
        and below its implicit conversions? A built-in variable (threadIdx.x, an unsigned int
        whose type the CUDA parse does not expose) may."""
        def readable(n) -> bool:
            if _BUILTIN_VAR_READ.match(self.text(n).strip()):
                return True
            return (not self._may_be_product(n)
                    and _canonical_kind(n) in self._COPY_OPERAND_KINDS
                    and _canonical_kind(_strip_parens(n) or n) in self._COPY_OPERAND_KINDS)
        try:
            return all(readable(n) for n in operands)
        except Exception:
            return False

    def _keeps_whole_when_traced(self, node) -> bool:
        """Would splitting the statement ``node`` change what the traced kernel does, so that
        instrument mode must keep it as written? Yes when it makes a class temporary that is not
        plain old data (_makes_temporary): a split ends the temporary's life at the end of its
        temp's statement, so its destructor runs before the rest of the source's statement
        (``out[0] = D(&y).v * y + y`` with a ``~D`` that writes y). And yes when any expression in
        it has a dependent type (_has_dependent_type): a temp would copy what the source binds,
        and an ``operator*`` that returns a reference to a type without a copy constructor makes
        the traced kernel fail to compile."""
        return self._makes_temporary(node) or self._has_dependent_type(node)

    @staticmethod
    def _has_dependent_type(node) -> bool:
        """Does any expression in ``node`` have a type that depends on a template parameter?
        Read by the type's spelling, not by an unexposed kind, which the CUDA parse also gives the
        built-in variables (threadIdx.x). An unreadable node counts."""
        try:
            stack = [node]
            while stack:
                c = stack.pop()
                stack.extend(_children(c))
                if not _kind_is_expression(c):
                    continue
                t = c.type
                canonical = t.get_canonical()
                if (t.spelling == "<dependent type>" or "DEPENDENT" in (t.kind.name, canonical.kind.name)
                        or "type-parameter" in canonical.spelling):
                    return True
            return False
        except Exception:
            return True

    def _makes_temporary(self, n) -> bool:
        """Does evaluating ``n`` create a class temporary that is not plain old data, whose
        destructor the source runs at the end of the full expression? A class-typed value that is
        not a named object, a member or element of one, or ``this`` is taken to be one (a
        construction, a conversion's or a call's class result, the copy of an argument)."""
        try:
            stack = [n]
            while stack:
                c = stack.pop()
                stack.extend(_children(c))
                if (_kind_is_expression(c) and _canonical_kind(c) == "RECORD"
                        and safe_kind(c) not in ("DECL_REF_EXPR", "MEMBER_REF_EXPR",
                                                 "ARRAY_SUBSCRIPT_EXPR", "PAREN_EXPR",
                                                 "CXX_THIS_EXPR")
                        and not c.type.get_canonical().is_pod()):
                    return True
            return False
        except Exception:
            return True

    def _reread_safe(self, n) -> bool:
        """Does evaluating ``n`` again, right after the first time, give the same value and do
        nothing else? A literal, a builtin register read, and a non-volatile read of a variable,
        or of a member or an element whose base and index are such reads. A call, a construction,
        a conversion function, an increment, a literal a macro spells (_same_when_spelled_again)
        or anything unrecognised is not."""
        if self._same_when_spelled_again(n):
            return True
        s = _strip_parens(n)
        k = safe_kind(s) if s is not None else ""
        if k not in ("DECL_REF_EXPR", "MEMBER_REF_EXPR", "ARRAY_SUBSCRIPT_EXPR") or _volatile(s):
            return False
        ch = [c for c in _children(s) if _kind_is_expression(c)]
        if k == "DECL_REF_EXPR":
            return not ch
        if k == "MEMBER_REF_EXPR":       # `this->m` written `m` has no base child
            return len(ch) <= 1 and all(safe_kind(_strip_parens(c) or c) == "CXX_THIS_EXPR"
                                        or self._reread_safe(c) for c in ch)
        return len(ch) == 2 and all(self._reread_safe(c) for c in ch)

    def _order_free(self, n) -> bool:
        """A literal or a builtin register read: the same whenever it is evaluated."""
        if _BUILTIN_VAR_READ.match(self.text(n).strip()):
            return True
        s = _strip_parens(n)
        return s is not None and safe_kind(s) in _PURE_LITERAL_KINDS

    def _may_be_zero(self, n, depth: int = 4) -> bool:
        """May ``n`` be a zero that the compiler sees as a constant and drops from a sum (``x -
        0.0f`` is ``x``, and so is ``x + 0.0f`` under fast math), so that the sum is its other
        operand? A literal that may be zero (_literal_may_be_zero, which does not read a macro's
        spelling); a const or constexpr variable or member whose initializer may be zero, or
        that has none in sight; a template's non-type parameter; an enumerator whose value is
        zero; a value-initialization (``float{}``); and each of these under parentheses, casts
        and a sign. Not a variable that is not const, nor a helper's parameter: inlining and
        constant propagation can make either zero too, but counting them would leave every
        accumulation unprobed, so that gap is named in HEADLESS.md instead."""
        s = _strip_parens(n)
        if s is None or depth <= 0:
            return True                          # a wrapper of several children, or too deep
        k = safe_kind(s)
        ch = [c for c in _children(s) if _kind_is_expression(c)]
        if k in _PURE_LITERAL_KINDS:
            return _literal_may_be_zero(self.text(s))
        if k in _CAST_KINDS or k == "INIT_LIST_EXPR":
            return not ch or self._may_be_zero(ch[-1], depth)
        if k == "UNARY_OPERATOR" and ch:
            pre, post = _unary_ops(s, self.src)
            return pre in ("-", "+") and not post and self._may_be_zero(ch[0], depth)
        if k not in ("DECL_REF_EXPR", "MEMBER_REF_EXPR"):
            return False
        try:
            d = s.referenced
            dk = safe_kind(d) if d is not None else ""
            if dk == "ENUM_CONSTANT_DECL":
                return d.enum_value == 0
            if dk == "TEMPLATE_NON_TYPE_PARAMETER":
                return True
            if dk not in ("VAR_DECL", "FIELD_DECL") or not d.type.is_const_qualified():
                return False
            init = [c for c in _children(d) if _kind_is_expression(c)]
        except Exception:
            return True                          # an unreadable declaration may hold zero
        return not init or self._may_be_zero(init[-1], depth - 1)

    def _sum_may_be_product(self, node, a, b) -> bool:
        """May ``node``, the sum or difference of ``a`` and ``b``, be a product the compiler can still
        fuse: one of them a zero it drops (_may_be_zero) and the other a possible product? ``(a * b -
        0.0f) + c`` is ``a * b + c`` to LLVM, one FFMA in the plain build. And so may a double sum
        or difference of a possible product: LLVM computes ``(float)(x * y + 1.0)`` of floats as a
        float sum, but only while the double sum has no other use, and the product may then fuse
        into it. Whether its result is ever made a float is not asked."""
        return (any(self._may_be_zero(z) and self._may_be_product(p) for z, p in ((a, b), (b, a)))
                or _canonical_kind(node) == "DOUBLE"
                and (self._may_be_product(a) or self._may_be_product(b)))

    def _cast_may_be_product(self, cast, operand) -> bool:
        """May the cast ``cast`` hand on a product held in ``operand``? A cast to the operand's own
        type does. So may one between float and double: LLVM computes ``(float)(x * 0.5)`` of a float
        x as the float product ``x * 0.5f``, which rounds the same, and narrows ``(double)(x * y)``
        back. Whether a double operand holds a float's value is not asked."""
        to, of = _canonical_kind(cast), _canonical_kind(operand)
        return (to == of or {to, of} == {"FLOAT", "DOUBLE"}) and self._may_be_product(operand)

    def _same_when_spelled_again(self, n) -> bool:
        """Does ``n``'s source text, written a second time or in another order, give the same
        value: a builtin register read, or a literal the source spells as one (_LITERAL_SPELLING)?
        Not a literal a macro expands to: ``__COUNTER__`` counts up at each spelling, so a copy
        that spells it again changes the product's operand and every later count."""
        if not self._order_free(n):
            return False
        if _BUILTIN_VAR_READ.match(self.text(n).strip()):
            return True
        return _LITERAL_SPELLING.fullmatch(self.text(_strip_parens(n)).strip()) is not None

    def _binop(self, n) -> str:
        """``n``'s binary operator as clang knows it (_op_kind), for the operators the product
        rules ask about, so that `#define MULEQ *=` reads as ``*=``; else its spelling between
        the operands."""
        return _BINOP_BY_KIND.get(_op_kind(n, "Binary")) or self._op_between(n)

    def _may_be_product(self, n) -> bool:
        """May ``n``'s value be a floating-point product the compiler can still fuse into an add,
        so that a probe of it, a second use, would stop that? A multiply; a negation of one, or a
        cast of one to its own type or between float and double (_cast_may_be_product); any
        division, because nvcc turns one by a constant power of two
        into a multiply (``x / 2.0`` is ``x * 0.5``), inlining and constant propagation can make
        any divisor held in a register such a constant (``const double h = 0.5``), and fast
        math, which a user kernel builds with unless it asks otherwise (rsi_core.mathmode),
        lowers every float ``x / y`` to ``x * rcp(y)``; a sum or difference of a possible
        product and a zero the compiler drops, or a double one of a possible product
        (_sum_may_be_product); a call of code that may end
        in a multiply (_call_may_return_product); a ternary with such an arm beside a literal one
        (LLVM moves an add into the arms of that select); and a read of anything that may live in
        registers (_register_like: a variable, a reference, a member or element of a local, what
        a pointer that may point at a local reaches), whose value this does not follow. Not a
        load through a kernel's pointer parameter or of a variable in memory, a literal, any
        other sum, a call of the toolkit, or any other operation."""
        s = _strip_parens(n)
        if s is None:
            return _is_floating(n)
        if not _is_floating(s):
            return False
        k = safe_kind(s)
        ch = [c for c in _children(s) if _kind_is_expression(c)]
        if k == "BINARY_OPERATOR" and len(ch) == 2:
            op = self._binop(s)
            if op in ("*", "/"):
                return True
            if op in ("+", "-"):
                return self._sum_may_be_product(s, *ch)
            return op in ("=", ",") and self._may_be_product(ch[1])    # their value is the right one
        if k == "COMPOUND_ASSIGNMENT_OPERATOR" and len(ch) == 2:
            op = self._binop(s)
            if op in ("+=", "-="):
                return self._sum_may_be_product(s, *ch)
            return op in ("*=", "/=")
        if k == "UNARY_OPERATOR" and ch:
            pre, post = _unary_ops(s, self.src)
            if pre == "*" and not post:
                return self._register_like(s)
            if "++" in (pre, post) or "--" in (pre, post):
                return self._register_like(ch[0])      # the variable's value, old or new
            return pre in ("-", "+") and not post and self._may_be_product(ch[0])
        if k in _CAST_KINDS and ch:
            return self._cast_may_be_product(s, ch[-1])
        if k == "CONDITIONAL_OPERATOR" and len(ch) == 3:
            return (any(self._may_be_product(c) for c in ch[1:])
                    and any(self._order_free(c) for c in ch[1:]))
        if k == "CALL_EXPR":
            return self._call_may_return_product(s)
        if k in ("DECL_REF_EXPR", "MEMBER_REF_EXPR", "ARRAY_SUBSCRIPT_EXPR"):
            return self._register_like(s)
        return k in ("UNEXPOSED_EXPR", "")       # a wrapper of several children: unknown

    def _call_may_return_product(self, call) -> bool:
        """May this call's floating-point result be a product that the compiler fuses into an add
        once it inlines the call? Only the callee decides, never how the caller uses the value. A
        function defined in the translation unit outside every system header (the project's own
        helpers, which nvcc inlines) may, and so may an unknown callee, the calls in
        _PRODUCT_CALLS (an operator* or operator[], __hmul, __hmul2 and __fdividef) and the math
        functions whose fast-math form ends in a multiply (_FAST_MATH_PRODUCT_CALLS). Any other
        toolkit function (the rest of the math library, the other intrinsics) and one only declared
        here are taken not to, though a libdevice function whose inlined body ends in a multiply
        still could (HEADLESS.md says so)."""
        if not _is_floating(call):
            return False
        try:
            ref = call.referenced
        except Exception:
            ref = None
        if ref is None:
            return True
        if (ref.spelling or "") in _PRODUCT_CALLS | _FAST_MATH_PRODUCT_CALLS:
            return True
        try:
            if C.conf.lib.clang_Location_isInSystemHeader(ref.location):
                return False
            definition = ref.get_definition()
            if definition is None:               # defined elsewhere, so never inlined here, unless
                return _leaves_out_body(ref)     # the parse left its body out
            return True
        except Exception:
            return True

    def _mark_call(self, em: _Emit, call, may_be_product: bool) -> None:
        """Leave the temp ``em`` of ``call`` unprobed when its value may be a product, and say why
        a call that is unprobed has no record (_Emit.not_recorded), where the split can."""
        if may_be_product:
            em.no_probe = True
        if em.no_probe:
            em.not_recorded = (RETURNS_PRODUCT if may_be_product
                               else RETURNS_RECORD.get(self._record_held(call))
                               or (USES_ADDRESS if self._exposes_register_address(call) else ""))

    def _register_like(self, lv) -> bool:
        """May the object ``lv`` names live in registers, so that the compiler sees the value it
        holds rather than a memory access? A local or a parameter (references included), a member
        or element of one, and what a pointer reaches unless the pointer points into memory
        (_may_point_to_registers): after inlining and scalar replacement, ``*q`` of a helper's
        ``float* q`` that a caller pointed at its local array is a register. Not a global, static,
        __shared__, __constant__ or __device__ variable. Anything unrecognised may."""
        s = _strip_parens(lv)
        if s is None:
            return True
        k = safe_kind(s)
        ch = [c for c in _children(s) if _kind_is_expression(c)]
        if k == "DECL_REF_EXPR":
            return not self._in_memory(s)
        if k == "MEMBER_REF_EXPR":
            if not ch:
                return True                      # `m` of the object `this` names
            if _canonical_kind(ch[0]) == "POINTER":
                return self._may_point_to_registers(ch[0])      # p->m
            return self._register_like(ch[0])
        if k == "ARRAY_SUBSCRIPT_EXPR" and ch:
            base = _strip_parens(ch[0])          # through the decay of an array to a pointer
            if base is None:
                return True
            if _canonical_kind(base) in _ARRAY_TYPE_KINDS:
                return self._register_like(base)
            return self._may_point_to_registers(ch[0])
        if k == "UNARY_OPERATOR" and ch:
            if _unary_ops(s, self.src)[0] == "*":
                return self._may_point_to_registers(ch[0])
            return True
        return True

    def _may_point_to_registers(self, p) -> bool:
        """May the pointer ``p`` point at an object the compiler keeps in registers? Not when it
        is, through casts and integer offsets, a parameter of a __global__ kernel that the kernel
        never writes (the host passed it, so it points into memory; _param_written), a variable
        in memory (_in_memory: a __shared__ array, a global pointer), or the address of an object
        that is not register-like (``&in[i]``, ``&smem[k]``). Any other pointer may: a local one,
        the address of a local, a kernel's parameter it assigns (``p = w;``), or a helper's
        parameter, which a caller may have pointed at its own local."""
        s = _strip_parens(p)
        for _ in range(16):
            k = safe_kind(s) if s is not None else ""
            ch = [c for c in _children(s) if _kind_is_expression(c)] if k else []
            if k == "UNARY_OPERATOR" and ch and _unary_ops(s, self.src) == ("&", ""):
                return self._register_like(ch[0])
            if k == "BINARY_OPERATOR" and len(ch) == 2 and self._binop(s) in ("+", "-"):
                ptrs = [c for c in ch if _canonical_kind(c) == "POINTER"
                        or _canonical_kind(c) in _ARRAY_TYPE_KINDS]
                if len(ptrs) != 1:
                    return True
                s = _strip_parens(ptrs[0])
            elif k in _CAST_KINDS and ch:
                s = _strip_parens(ch[-1])
            else:
                break
        if s is None or safe_kind(s) != "DECL_REF_EXPR" \
                or _canonical_kind(s) not in ("POINTER",) + tuple(_ARRAY_TYPE_KINDS):
            return True                          # also `i[p]`, whose first child is the index
        if self._in_memory(s):
            return False
        try:
            from .split_collect import is_global_fn     # split_collect imports this module
            d = s.referenced
            return not (d is not None and safe_kind(d) == "PARM_DECL"
                        and is_global_fn(d.semantic_parent) and not self._param_written(d))
        except Exception:
            return True

    def _param_written(self, param) -> bool:
        """May the kernel's body change what its parameter ``param`` holds? Only a read is sure
        not to: a use of the parameter under an implicit conversion, which is how libclang shows
        clang's lvalue-to-rvalue read (an unexposed expression). Any other use (an assignment, an
        increment, its address taken, a reference bound to it, a parenthesized or unevaluated
        use) may write it. Asked once per parameter."""
        loc = param.location
        key = (loc.file.name if loc.file is not None else "", loc.offset)
        if key not in self._param_writes:
            written = True
            try:
                stack = [(c, param.semantic_parent) for c in param.semantic_parent.get_children()]
                written = False
                while stack and not written:
                    n, parent = stack.pop()
                    if safe_kind(n) == "DECL_REF_EXPR" and n.referenced == param:
                        written = safe_kind(parent) != "UNEXPOSED_EXPR"
                    stack.extend((c, n) for c in n.get_children())
            except Exception:
                written = True
            self._param_writes[key] = written
        return self._param_writes[key]

    def _exposes_register_address(self, n) -> bool:
        """Is ``n``'s value computed from the address of an object that may live in registers: an
        object pointer anywhere in it for which _may_point_to_registers holds (``&w[1]``,
        ``reinterpret_cast<uintptr_t>(&w[0])``, ``p + 1`` of a local pointer), except below a
        subscript's base, a dereference or a member access through a pointer, which read the
        object rather than its address, and inside sizeof, alignof, typeid or noexcept, which
        never evaluate their operand (``sizeof(w)``)? A probe of such a value, or of anything
        computed from it, would make the address escape, so the object would live in memory in
        the traced build alone. An unreadable node counts. Memoized per statement."""
        try:
            e = n.extent
            key = (n.hash, e.start.offset, e.end.offset)
        except Exception:
            return True
        if key not in self._exposed:
            self._exposed[key] = self._find_register_address(n)
        return self._exposed[key]

    def _find_register_address(self, n) -> bool:
        try:
            t = n.type.get_canonical() if _kind_is_expression(n) else None
            if t is not None and (t.kind.name in _ARRAY_TYPE_KINDS or t.kind.name == "POINTER"
                                  and not t.get_pointee().kind.name.startswith("FUNCTION")) \
                    and self._may_point_to_registers(n):
                return True
            k = safe_kind(n)
            ch = [c for c in _children(n) if _kind_is_expression(c)]
            if k == "ARRAY_SUBSCRIPT_EXPR":
                ch = ch[1:]                          # the index; the base is read through
            elif k == "UNARY_OPERATOR" and _unary_ops(n, self.src)[0] == "*":
                ch = []
            elif k == "MEMBER_REF_EXPR" and ch and _canonical_kind(ch[0]) == "POINTER":
                ch = []                              # p->m
            elif k in ("CXX_UNARY_EXPR", "CXX_TYPEID_EXPR", "CXX_NOEXCEPT_EXPR"):
                ch = []                              # sizeof, alignof, typeid, noexcept: unevaluated
            return any(self._exposes_register_address(c) for c in ch)
        except Exception:
            return True

    def _record_held(self, n) -> frozenset:
        """What ``n``'s value may hold that a probe of it would expose (_held), when it is a struct,
        class or vector; nothing for any other value."""
        return (self._held(n.type) if _canonical_kind(n) in ("RECORD", "VECTOR", "EXTVECTOR")
                else frozenset())

    def _held(self, t, depth: int = 0) -> frozenset:
        """What a value of type ``t`` may hold that a probe of it would expose, in itself, a field, a
        base or an element of an array or a vector: "product" for a floating-point member, which a
        probe is a second use of, and "address" for a pointer. A dependent or unreadable type counts
        as both, and so does nesting deeper than 8."""
        both = frozenset(("product", "address"))
        try:
            c = t.get_canonical()
            kind = c.kind.name
            if depth > 8 or kind in ("DEPENDENT", "UNEXPOSED"):
                return both
            if kind in _FLOAT_KINDS:
                return frozenset(("product",))
            if kind in ("POINTER", "MEMBERPOINTER"):
                return frozenset(("address",))
            if kind in _ARRAY_TYPE_KINDS or kind in ("VECTOR", "EXTVECTOR"):
                return self._held(c.element_type, depth + 1)
            if kind != "RECORD":
                return frozenset()                   # an integer, a bool, an enum
            name = c.spelling.replace("const ", "").replace("volatile ", "").replace("struct ", "")
            if name.strip() in _FLOAT_RECORDS:
                return frozenset(("product",))
            return frozenset().union(*(
                self._held(f.type, depth + 1) for f in c.get_declaration().get_children()
                if safe_kind(f) in ("FIELD_DECL", "CXX_BASE_SPECIFIER")))
        except Exception:
            return both

    def _in_memory(self, ref_expr) -> bool:
        """Does this decl-ref name a variable that lives in memory: one at file or namespace
        scope, a static or extern one, or a __shared__, __constant__ or __device__ one? The shim
        parse defines __shared__ and __constant__ away, so there they are read off the source
        text in front of the declaration."""
        try:
            d = ref_expr.referenced
            if d is None or safe_kind(d) != "VAR_DECL":
                return False
            if safe_kind(d.semantic_parent) not in FUNC_KINDS \
                    or d.storage_class.name in ("STATIC", "EXTERN"):
                return True
            if any(safe_kind(c) in ("CUDASHARED_ATTR", "CUDACONSTANT_ATTR", "CUDADEVICE_ATTR")
                   for c in d.get_children()):
                return True
            return self._declared_with(d, (b"__shared__", b"__constant__"))
        except Exception:
            return False

    def _declared_with(self, decl, words) -> bool:
        """Does one of ``words`` stand in front of the name ``decl`` declares, within its
        declaration statement in this source (comments and literals masked, _code_src)? False for
        a declaration in another file, or behind a macro of its own: then it is not known."""
        loc = decl.location
        if loc.file is None or (_realpath_cached(loc.file.name, self._rp_cache)
                                != _realpath_cached(self.source_path, self._rp_cache)):
            return False
        code = self._code_src(decl.translation_unit, loc.file)
        start = min(decl.extent.start.offset, loc.offset)
        lo = max(code.rfind(ch, 0, start) + 1 for ch in (b";", b"{", b"}"))
        return any(re.search(rb"\b" + w + rb"\b", code[lo:loc.offset]) for w in words)

    def _store_may_hold_product(self, node) -> bool:
        """Does the assignment ``node`` store a floating-point value that may be an unfused
        product into an object that may live in registers? Its in-place probe would then be a
        second use of that product. A store to memory is already a use, so probing it changes
        nothing."""
        n = _unwrap(node)
        if safe_kind(n) not in ("BINARY_OPERATOR", "COMPOUND_ASSIGNMENT_OPERATOR"):
            return False
        ch = [c for c in _children(n) if _kind_is_expression(c)]
        if len(ch) != 2 or not _is_floating(ch[0]) or not self._register_like(ch[0]):
            return False
        op = self._binop(n)
        if op in ("*=", "/="):
            return True
        if op in ("+=", "-="):
            return self._sum_may_be_product(n, *ch)        # `x += z` of a zero z keeps x's value
        return op == "=" and self._may_be_product(ch[1])

    def _term_may_be_product(self, node) -> bool:
        """Does the compound assignment ``node`` add a possible unfused product to a floating-point
        object (``acc += a[k] * b[k]``)? Where the compiler knows the object is zero, as on the
        first trip of an unrolled loop under fast math, the sum is the product itself, and a probe
        of the sum would be a second use of that product. An object in memory counts too, because
        the compiler forwards a zero it has just stored there (``part[t] = 0.0f``)."""
        n = _unwrap(node)
        ch = [c for c in _children(n) if _kind_is_expression(c)]
        return (safe_kind(n) == "COMPOUND_ASSIGNMENT_OPERATOR" and len(ch) == 2
                and _is_floating(ch[0]) and self._may_be_product(ch[1]))

    def _ordered_pair(self, lhs, rhs, sequenced, leaf_effects=False):
        """Both operands lowered, ``(lhs emits, lhs text, rhs emits, rhs text)``. Order barrier
        (as in _split_args): a left operand that stays inline yet computes is sequenced first
        in C++17, so hoisting the right one would run it first: `(x = 2) << (x + x)` gives
        2<<2 instead of 2<<4. A left operand split in part may still leave an effect inline
        (``(h(z) + (x = 3)) << f(x)`` on the unresolved-overload path): _keeps_order, and then the
        right one stays whole. With ``leaf_effects`` (the unresolved-overload path, which keeps no
        read ahead of a hoist as _tr_binary does) a leaf left operand asks it too:
        ``(x = S{2}).v << f(x)``, ``flag << poke(x)``."""
        e1, lt = self.tr(lhs, False)
        ask = sequenced and (bool(e1) or leaf_effects and self._order_trivial(lhs))
        barrier = ask and self._keeps_order(lhs, e1, rhs)
        n_fx = len(self._fx)
        e2, rt = self._rhs_unless(rhs, barrier)
        if e2 and not e1 and not self._order_trivial(lhs):
            e2, rt = [], _paren_operand(self.text(rhs))
            self._forget_effects_since(n_fx)     # as _rhs_unless: the dropped temps were named
        return e1, lt, e2, rt

    def _sequenced(self, node, op: str) -> bool:
        """Does C++17 evaluate binary ``node``'s left operand first (<<, >>, .*, ->*)? By clang's
        operator kind where it has one: a macro may spell the operator (#define SHL <<)."""
        kind = _op_kind(node, "Binary")
        return kind in _SEQUENCED_KINDS if kind else op in _SEQUENCED_OPS

    def _tr_unary(self, node, need_lvalue):
        pre, post = _unary_ops(node, self.src)
        ch = _children(node)
        if not ch or "++" in (pre, post) or "--" in (pre, post):
            return [], self.text(node)
        e, ot = self.tr(ch[0], pre == "&")
        ot = _paren_operand(ot)
        if pre == "*" and need_lvalue:
            return e, f"*{ot}"
        emits, t = self._temp(e, self._decl_type(node), f"{pre}{ot}", pre, node, load=pre == "*",
                              arith=pre in ("-", "~"), fwd=pre == "+")
        if pre in ("-", "+") and self._may_be_product(ch[0]):
            emits[-1].no_probe = True    # -(a * b) + c fuses: the product's own copy shows it
        elif pre == "*" and self._may_be_product(node):
            emits[-1].no_probe = True    # *q may be a local in registers that holds a product
        return emits, t

    def _tr_subscript(self, node, need_lvalue):
        ch = _children(node)
        if len(ch) < 2:
            return [], self.text(node)
        base, index = ch[0], ch[-1]
        if need_lvalue:
            return self._store_subscript(node, base, index)
        eb, bt = self.tr(base, False)
        ei, it = self._rhs_unless(index, self._keeps_order(base, eb, index))   # base first
        emits = eb + ei
        # an array row cannot initialize a scalar temp: recover the element type from the base
        el = _array_element_type(base) if _is_dependent(node) else None
        el_scalar = (el is not None and el.get_canonical().kind.name in _SCALAR_KINDS)
        if not (self._value_temp_ok(node) or el_scalar):
            return emits, f"{bt}[{it}]"
        if el_scalar:
            dt = el.spelling or "auto"
            dt = dt.removeprefix("const ") if el.is_const_qualified() else dt
        else:
            dt = self._temp_decl_for(node)
        emits, t = self._temp(emits, dt, f"{bt}[{it}]", "[]", node, dtype=self._dtype_of(node),
                              load=True)
        if self._may_be_product(node):
            emits[-1].no_probe = True    # an element of a local array is a register after SROA
        return emits, t

    def _store_subscript(self, node, base, index):
        """A store target: split the index, keep the base and `base[idx_t] = value` (verified
        SASS-identical, docs/FINDINGS.md)."""
        if not self.split_store_index:
            return [], self.text(node)
        ei, it = self._rhs_unless(index, self._keeps_order(base, [], index))   # base first
        return ei, f"{self.text(base)}[{it}]"

    def _call_layout(self, node) -> Optional[Tuple["C.Cursor", List["C.Cursor"]]]:
        """``(callee, written_args)`` when ``node`` is structurally ``callee(args...)``."""
        ch = _children(node)
        if not ch:
            return None
        callee = ch[0]
        e, ce = node.extent, callee.extent
        if not _kind_is_expression(callee) or ce.start.offset != e.start.offset:
            return None
        args = [a for a in ch[1:] if a.extent.start.offset < a.extent.end.offset]
        if args:
            ok = re.fullmatch(rb"\s*\(\s*", self.src[ce.end.offset:args[0].extent.start.offset])
        else:
            ok = re.fullmatch(rb"\s*\(\s*\)\s*", self.src[ce.end.offset:e.end.offset])
        # an operator call or a macro-broken extent puts other text here
        return (callee, args) if ok else None

    def _order_trivial(self, node) -> bool:
        """Can ``node`` run after a hoisted sibling unobserved? Leaves and braced lists of
        leaves; anything that stays inline yet computes is an order barrier."""
        n = _unwrap(node)
        if safe_kind(n) == "INIT_LIST_EXPR":
            return all(self._order_trivial(c) for c in _children(n))
        return safe_kind(n) in _LEAF_KINDS

    def _split_args(self, args) -> Tuple[List[_Emit], List[str]]:
        emits: List[_Emit] = []
        texts: List[str] = []
        barrier = False
        seen: List[Tuple[int, int]] = []
        for a in args:
            e = a.extent
            r = (e.start.offset, e.end.offset)
            if any(r == s or (r[0] < s[1] and s[0] < r[1]) for s in seen):
                # One macro expanded to two arguments (`#define TWO_ARGS(x) (x), ((x) + 1)`):
                # re-emitting the range per argument changes the call (see tr()).
                raise UnreliableExtent(
                    "two call arguments share one macro expansion "
                    f"[{r[0]}:{r[1]}]")
            seen.append(r)
            if barrier:
                texts.append(self.text(a))
                continue
            ea, at = self.tr(a, False)
            texts.append(at)
            if ea:
                emits += ea
            elif not self._order_trivial(a):
                barrier = True
        return emits, texts

    def _unresolved_op(self, node, ch) -> Optional[Tuple[str, list]]:
        """``(operator token, operands)`` when a CALL_EXPR is an unresolved-overload
        operator expression."""
        opref = None
        operands = []
        for c in ch:
            kids = _children(c)
            if (safe_kind(c) == "DECL_REF_EXPR" and len(kids) == 1
                    and safe_kind(kids[0]) == "OVERLOADED_DECL_REF"):
                if opref is not None:
                    return None
                opref = c
            elif _kind_is_expression(c):
                operands.append(c)
        if opref is None or not operands:
            return None
        tok = self.text(opref).strip()
        if not tok or tok[0].isalpha() or tok[0] == "_":
            return None                    # an unresolved function name
        operands.sort(key=lambda c: c.extent.start.offset)
        return tok, operands

    def _tr_unresolved_op(self, node, op: str, operands: list, need_lvalue):
        """Hoist both operands of an unresolved-overload binary operator and name
        ``lhs OP rhs`` with ``auto``. The temp is never probed: an instantiation may make it a
        product (a ``*``, or a ``/`` that nvcc turns into one), whose probe would be
        a second use. Instrument mode keeps such a statement whole anyway (make_xform)."""
        if need_lvalue or len(operands) != 2 or op not in _COMPOSABLE_BINOPS:
            return [], "(" + self.text(node) + ")"
        le, lt, re_, rt = self._ordered_pair(operands[0], operands[1], op in _SEQUENCED_OPS,
                                             leaf_effects=True)
        emits = le + re_
        op_range = (operands[0].extent.end.offset, operands[1].extent.start.offset)
        if _is_dependent(node) or _is_scalar(node):
            emits, t = self._temp(emits, self._temp_decl_for(node), f"{lt} {op} {rt}", op, node,
                                  op_range, arith=True)
            emits[-1].no_probe = True
            return emits, t
        if emits:                          # compose-only
            return emits, f"({lt} {op} {rt})"
        return [], "(" + self.text(node) + ")"

    def _tr_call(self, node, need_lvalue):
        ch = _children(node)
        if not ch:
            return [], self.text(node)
        sp = node.spelling or ""
        if sp.startswith("operator"):
            return self._tr_operator_call(node, sp, ch, need_lvalue)
        uo = self._unresolved_op(node, ch)
        if uo is not None:
            return self._tr_unresolved_op(node, uo[0], uo[1], need_lvalue)
        layout = self._call_layout(node)
        if layout is None:
            # ctor call, operator call or macro-mangled extents
            return [], "(" + self.text(node) + ")"
        callee, args = layout
        callee_text = self.text(callee)
        try:
            # the referenced decl also catches a parenthesized or macro-aliased builtin
            r = _unwrap(callee).referenced
            ref_name = r.spelling if r is not None and r.spelling else callee_text
        except Exception:
            ref_name = callee_text
        if ref_name.startswith("__builtin_") \
                or callee_text.lstrip("( ").startswith("__builtin_"):
            # cicc keeps __builtin_assume_aligned's argument pointer type though the frontend
            # types the call void*, so a typed temp emits a store cicc rejects.
            return [], "(" + self.text(node) + ")"
        emits, argtexts = self._split_args(args)
        call = f"{callee_text}({', '.join(argtexts)})"
        if need_lvalue:
            return emits, call
        if _void_type(node):
            emits.append(_Emit(f"{call};", self._mk_part(callee_text, "", node)))
            return emits, ""
        if not (self._value_temp_ok(node) or _is_dependent(node)):
            # A class result whose copy may have effects stays inline; its args still split.
            if not emits:
                return [], "(" + self.text(node) + ")"
            return emits, call
        # A class or dependent result is always `auto`: under the real-CUDA parse its
        # spelling may lack the namespace (`thread_block` for `cg::thread_block`).
        ct = self._call_temp_type(node) if _is_scalar(node) else "auto"
        emits, t = self._temp(emits, ct, call, callee_text, node, fwd=True)
        # an inlined `return v * v;` fuses into the caller's add
        self._mark_call(emits[-1], node, self._call_may_return_product(node))
        return emits, t

    def _tr_operator_call(self, node, sp, ch, need_lvalue):
        operands = [c for c in ch if (_unwrap(c).spelling or "") != sp]
        if sp == "operator[]" and len(operands) == 2:
            base, index = operands
            if need_lvalue:
                return self._store_subscript(node, base, index)
            eb, bt = self.tr(base, True)
            ei, it = self._rhs_unless(index, self._keeps_order(base, eb, index))   # base first
            emits = eb + ei
            if not _is_scalar(node):
                return emits, f"{bt}[{it}]"
            emits, t = self._temp(emits, self._decl_type(node), f"{bt}[{it}]", "[]", node, load=True)
            # it may return a reference to a local in registers
            self._mark_call(emits[-1], node, self._may_be_product(node))
            return emits, t
        # kept verbatim, so reference/lvalue results survive when enclosing ops split
        if not need_lvalue and _is_scalar(node):
            emits, t = self._temp([], self._call_temp_type(node), _paren_operand(self.text(node)),
                                  sp, node, fwd=True)
            # a user operator may end in a multiply
            self._mark_call(emits[-1], node, self._call_may_return_product(node))
            return emits, t
        return [], _paren_operand(self.text(node))

    def _tr_ternary(self, node, need_lvalue):
        if need_lvalue:
            # An lvalue ternary: a value temp would redirect the store, and hoisting any of
            # the RHS diverges SASS on sm_103a (tests/robustness/lvalue_ternary_cast.cu).
            raise OpaqueStatement(
                "ternary used as an lvalue (store target): splitting around it "
                "perturbs SASS (sm_103a)")
        ch = _children(node)
        if len(ch) != 3:
            return [], self.text(node)
        cond, then, els = ch
        e, ct = self.tr(cond, False)
        then_e, at = self.tr(then, False)
        els_e, bt = self.tr(els, False)
        dt = self._decl_type(node)
        if not then_e and not els_e:
            emits, t = self._temp(e, dt, f"{ct} ? ({at}) : ({bt})", "?:", node)
            if self._may_be_product(node):
                emits[-1].no_probe = True
            return emits, t
        t = self._newtmp()
        pdt = "" if dt == "auto" else dt
        # Branches split via if/else so each one's work runs only on its path.
        e.append(_Emit(f"{dt} {t};", self._mk_part("?:", t, node, dtype=pdt),
                       comment=f"{self._short(self.text(node))}   [?: result]"))
        e.append(_Emit(f"if ({ct}) {{",
                       self._mk_part("?:", "", cond, cond=True),
                       comment="?: then-branch (evaluate only when true)"))
        self._arm(e, then_e, f"{t} = {at};", self._mk_part("?", "", then, dtype=pdt),
                  f"{self._short(self.text(then))} (?: then-value)")
        e.append(_Emit("} else {", None, comment="?: else-branch (evaluate only when false)"))
        self._arm(e, els_e, f"{t} = {bt};", self._mk_part(":", "", els, dtype=pdt),
                  f"{self._short(self.text(els))} (?: else-value)")
        e.append(_Emit("}", None))
        return e, t

    @staticmethod
    def _arm(emits: List[_Emit], body: List[_Emit], assign: str, part: Part,
             comment: str) -> None:
        """One branch of a split ``&&``/``||``/``?:``: its own emits one level in, then the
        move of its value into the result temp."""
        for em in body:
            em.indent += 4
        emits += body
        emits.append(_Emit(assign, part, indent=4, comment=comment))

    def _tr_cast(self, node, need_lvalue):
        if need_lvalue:
            # A reference cast is an lvalue (`(float&)u = v;`): a value temp would silently
            # redirect the store. Parens preserve lvalue-ness.
            return [], "(" + self.text(node) + ")"
        ch = _children(node)
        if not ch:
            return [], self.text(node)
        operand = ch[-1]
        e = node.extent
        prefix = self.src[e.start.offset:operand.extent.start.offset].decode("utf-8", "replace")
        suffix = self.src[operand.extent.end.offset:e.end.offset].decode("utf-8", "replace")
        eo, ot = self.tr(operand, False)
        emits, t = self._temp(eo, self._decl_type(node), f"{prefix}{ot}{suffix}", prefix.strip(),
                              node, cast=True)
        if self._cast_may_be_product(node, operand):
            emits[-1].no_probe = True    # it may hand on a product to an add (_cast_may_be_product)
        return emits, t

    #: the lowering of each expression kind tr() splits (any cast kind is "CAST")
    _TR_BY_KIND = {"BINARY_OPERATOR": _tr_binary, "COMPOUND_ASSIGNMENT_OPERATOR": _tr_binary,
                   "UNARY_OPERATOR": _tr_unary, "ARRAY_SUBSCRIPT_EXPR": _tr_subscript,
                   "CALL_EXPR": _tr_call, "CONDITIONAL_OPERATOR": _tr_ternary, "CAST": _tr_cast}

    def _stmt_end(self, node: "C.Cursor") -> int:
        """Just past the statement's ``;``, which its extent may stop short of."""
        end = node.extent.end.offset
        if self.src[end - 1:end] == b";":
            return end
        m = _TO_SEMI.match(self.src, end)
        return m.end() if m else end

    def _indent_of(self, off: int) -> str:
        ls = self.src.rfind(b"\n", 0, off) + 1
        seg = self.src[ls:off]
        ind = seg[:len(seg) - len(seg.lstrip(b" \t"))] if seg.strip() else seg
        return ind.decode("utf-8", "replace")

    def _name_part(self, var: "C.Cursor") -> Part:
        loc = var.location
        name = var.spelling or ""
        return Part(
            out_line=0, op="=", temp="",
            start_off=loc.offset, end_off=loc.offset + len(name),
            start_line=loc.line, start_col=loc.column,
            end_line=loc.line, end_col=loc.column + len(name),
            text=name, op_start_off=loc.offset, op_end_off=loc.offset + len(name),
            dtype=self._dtype_of(var), decl=True,
        )

    def _set_alias(self, emits: List[_Emit], rt: str, name: str) -> None:
        """Same-statement alias rule: when the statement stores temp ``rt`` unmodified into
        a named target, that temp's parts carry the name (a &&/|| seed has two parts)."""
        if not name:
            return
        for em in emits:
            if em.part is not None and em.part.temp == rt:
                em.part.alias = name

    def _atomic_xform(self, node: "C.Cursor", op: str = "", *,
                      assign: bool = False, decl: bool = False,
                      cond: bool = False) -> _StmtXform:
        """Re-emit the statement verbatim (trivially SASS-preserving) with a Part, so the UI
        can map its SASS instead of greying it out."""
        start = node.extent.start.offset
        end = self._stmt_end(node)
        text = self.src[start:end].decode("utf-8", "replace")
        dt = self._dtype_of(node) if _kind_is_expression(node) else ""
        em = _Emit(text, self._mk_part(op, "", node, dtype="" if dt == "void" else dt,
                                       assign=assign, decl=decl, cond=cond))
        if assign:
            # Only the verbatim store's own probe can show its value. A function-like macro
            # expanding to a statement also reaches here (`STAMP(out[i] = x)`), and probing
            # it would fail ("expected an expression"): require a top-level assignment. A store
            # that may keep a product in a register is not probed: the probe would be a second
            # use of it (x *= y; ... x + c).
            em.probe_ok = (_toplevel_assign(text) and self._store_probe_ok(node)
                           and not self._store_may_hold_product(node))
        return _StmtXform(start=start, end=end, indent=self._indent_of(start),
                          emits=[em], atomic=True)

    def make_xform(self, tag: str, node: "C.Cursor",
                   hoist: bool = True) -> Optional[_StmtXform]:
        """Build one statement transform. One that crosses a preprocessor directive is
        tracked verbatim (a rewrite would bake in one macro configuration) and unprobed. A split
        that would change what the traced kernel does carries the statement as written for
        instrument mode (_with_traced_form)."""
        n0 = len(self.notes)
        ctr0 = self._ctr
        xf = self._make_xform(tag, node, hoist)
        if xf is None or not self._spans_directive(node, xf.start, xf.end):
            return self._with_traced_form(tag, node, xf)
        if not xf.atomic:
            del self.notes[n0:]           # the discarded attempt leaves no notes or temps
            self._ctr = ctr0
            try:
                xf = self._make_xform(tag, node, hoist=False)
            except Exception:
                return None
            if xf is None or not xf.atomic:
                return None
            why = "tracked verbatim (a rewrite would bake in one macro configuration)"
        else:
            why = "left unprobed (a probe's argument list cannot hold a directive)"
        self.notes.append(f"line {node.extent.start.line}: statement spans a preprocessor directive; {why}")
        return xf.unprobed()

    def _with_traced_form(self, tag: str, node: "C.Cursor",
                          xf: Optional[_StmtXform]) -> Optional[_StmtXform]:
        """``xf``, carrying in ``xf.instrumented`` the statement as written, for instrument mode to
        emit instead (split_emit._splice_file), when splitting it there would change what the
        traced kernel does (_keeps_whole_when_traced). The verified split is untouched: a build
        checks its SASS. The kept statement is its own unsplit transform when that covers the same
        bytes, else the bytes themselves."""
        if xf is None or xf.atomic or not self._keeps_whole_when_traced(node):
            return xf
        try:
            whole = self._make_xform(tag, node, hoist=False)
        except Exception:
            whole = None
        if whole is None or not whole.atomic or (whole.start, whole.end) != (xf.start, xf.end):
            text = self.src[xf.start:xf.end].decode("utf-8", "replace")
            whole = _StmtXform(start=xf.start, end=xf.end, indent=xf.indent,
                               emits=[_Emit(text, None)], atomic=True)
        xf.instrumented = whole
        return xf

    def _make_xform(self, tag: str, node: "C.Cursor", hoist: bool = True) -> Optional[_StmtXform]:
        """The transform of one target by its tag (``_XFORM_BY_TAG``), or None for a tag no
        maker knows. A maker returns a finished transform, or the statement's emits."""
        ctr0 = self._ctr
        start = node.extent.start.offset
        end = self._stmt_end(node)
        indent = self._indent_of(start)
        self._lo, self._hi = start, end
        self._macro_claimed = set()
        self._fx = {}
        self._exposed = {}
        make = self._XFORM_BY_TAG.get(tag)
        if make is None:
            return None
        got = make(self, tag, node, hoist, ctr0)
        if isinstance(got, list):
            return _StmtXform(start=start, end=end, indent=indent, emits=got)
        return got

    def _decl_init(self, decl_stmt: "C.Cursor"):
        """``(var, initializer, the declaration's text before it)`` of a one-variable
        declaration initialized with ``=`` (not braces or parens), else None."""
        decls = [c for c in _children(decl_stmt) if safe_kind(c) == "VAR_DECL"]
        init = next((c for c in reversed(_children(decls[0])) if _kind_is_expression(c)),
                    None) if len(decls) == 1 else None
        if init is None:
            return None
        head = self.src[decl_stmt.extent.start.offset:init.extent.start.offset]
        return (decls[0], init, head.decode("utf-8", "replace")) if b"=" in head else None

    def _hoist_decl(self, var, init, ctr0: int, head: str):
        """The emits of ``head + temp;`` once ``init`` split into temps, else None."""
        emits, rt = self.tr(init, safe_kind(var.type) in ("LVALUEREFERENCE", "RVALUEREFERENCE"))
        if self._ctr == ctr0:
            return None
        self._set_alias(emits, rt, var.spelling or "")
        return emits + [_Emit(f"{head}{rt};", self._name_part(var))]

    def _xf_decl(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        got = self._decl_init(node) if hoist else None
        # constexpr: the initializer may not become a temp
        if got is not None and not self._is_constexpr_decl(node, got[1].extent.start.offset):
            emits = self._hoist_decl(got[0], got[1], ctr0, got[2])
            if emits is not None:
                return emits
        return self._atomic_xform(node, "=", decl=True)

    def _xf_assign(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        if not hoist:
            return self._atomic_xform(node, "=", assign=True)
        # Expression children by offset handles both builtin '=' and an operator= call
        # (whose children include the operator ref); the node may be an UNEXPOSED wrapper.
        ch = [c for c in _children(_unwrap(node)) if _kind_is_expression(c)]
        ch.sort(key=lambda c: c.extent.start.offset)
        if len(ch) < 2:
            return self._atomic_xform(node, "=", assign=True)
        lhs, rhs = ch[0], ch[-1]
        erhs, rt = self.tr(rhs, False)
        try:
            elhs, lt = self.tr(lhs, True)
        except Exception as ex:
            if "ternary" in str(ex).lower():
                # sm_103a: splitting only the RHS of a ternary-lvalue store diverges SASS
                raise
            # any other untransformable lvalue (overloaded operator[] on llm.c's
            # Packed128, a macro-heavy target) stays verbatim; the RHS still splits
            elhs, lt = [], " ".join(self.text(lhs).split())
        if self._ctr == ctr0:
            return self._atomic_xform(node, "=", assign=True)
        self._set_alias(erhs, rt, " ".join(self.text(lhs).split()))
        return self._store(erhs + elhs, "=", lhs, lt, rt, node)

    def _store(self, emits: List[_Emit], op: str, lhs, lt: str, rt: str, node) -> List[_Emit]:
        """``emits`` and the store ``lt op rt;``, probed in place. A plain ``=`` of the statement's
        own temp is not probed, because that temp's probe already shows the stored value. A
        compound store of its own temp is probed: the temp holds only the term (``s += t0``), and
        the probe shows the value the variable takes, unless the term may be a product
        (_term_may_be_product)."""
        em = _Emit(f"{lt} {op} {rt};",
                   self._mk_part(op, "", lhs, dtype=self._dtype_of(lhs), assign=True))
        own = self._is_own_temp(rt)
        em.probe_ok = (not (own and (op == "=" or self._term_may_be_product(node)))
                       and self._store_probe_ok(node)
                       and not self._store_may_hold_product(node))
        return emits + [em]

    def _xf_compound(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        op = self._op_between(node)
        if not hoist or not op:
            # no readable operator: `acc  t0;` would be emitted
            return self._atomic_xform(node, op, assign=True)
        ch = _children(node)
        lhs, rhs = ch[0], ch[-1]
        erhs, rt = self.tr(rhs, False)
        elhs, lt = self.tr(lhs, True)
        if self._ctr == ctr0:
            return self._atomic_xform(node, op, assign=True)
        # the stored value is lhs OP rhs, not the temp: no alias, and the store has its own probe
        return self._store(erhs + elhs, op, lhs, lt, rt, node)

    def _xf_call(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        sp_name = node.spelling or ""
        if sp_name.startswith("operator"):
            # `out[i] = v;` on a class element (__nv_bfloat16 under the real-CUDA parse) is
            # an operator= call: handled like an assignment
            return self._make_operator_stmt(node, sp_name, hoist, ctr0)
        layout = self._call_layout(node)
        if layout is None:
            return self._atomic_xform(node, sp_name)
        callee, args = layout
        callee_text = self.text(callee)
        if not hoist:
            return self._atomic_xform(node, callee_text)
        # the same order barrier as expression calls
        emits, argtexts = self._split_args(args)
        if self._ctr == ctr0:
            return self._atomic_xform(node, callee_text)
        emits.append(_Emit(f"{callee_text}({', '.join(argtexts)});",
                           self._mk_part(callee_text, "", node)))
        return emits

    def _xf_return(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        ch = [c for c in _children(node) if _kind_is_expression(c)]
        if not ch or not hoist:
            return self._atomic_xform(node, "return")
        emits, rt = self.tr(ch[0], False)
        if self._ctr == ctr0:
            return self._atomic_xform(node, "return")
        emits.append(_Emit(f"return {rt};",
                           self._mk_part("return", "", ch[0],
                                         dtype=self._dtype_of(ch[0]))))
        return emits

    def _xf_opaque(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        self.notes.append(
            f"line {node.extent.start.line}: statement kind unknown to python "
            "clang bindings (libclang newer than bindings); tracked verbatim")
        return self._atomic_xform(node)

    def _xf_flow(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        word = self.text(node).strip().split()
        return self._atomic_xform(node, word[0].rstrip(";") if word else "")

    def _xf_cond(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        """Conditions stay inline (loop conditions re-evaluate each iteration; hoisted
        else-if heads perturb ptxas scheduling). for/while conditions move to their own
        physical line so their SASS attributes separately (whitespace-only)."""
        xf = self._atomic_xform(node, cond=True)
        if_start = getattr(node, "_lis_if_start", None)
        if getattr(node, "_lis_const_ctx", False) or (
                if_start is not None
                and self._macro_hides_constexpr(if_start,
                                                node.extent.start.offset)):
            # `if constexpr (C)`: C must stay a constant expression, and __lis_probe is an
            # ordinary device function ("expression must have a constant value").
            return xf
        # a class-typed condition is never probed (the probe copies by value), nor one computed
        # from the address of an object that may live in registers
        xf.emits[0].probe_ok = _is_scalar(_unwrap(node)) and not self._exposes_register_address(node)
        xf.emits[0].probes = self._cond_operand_probes(node, xf.start, xf.end)
        if tag in ("forcond", "whilecond"):
            xf.break_before = True
            xf.break_after = (tag == "whilecond")
            xf.emits[0].indent = 4
        return xf

    def _xf_incr(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        xf = self._atomic_xform(node)
        pr = self._incr_probe(node, xf.start, xf.end)
        # redundant when the loop condition probes the same variable on every check
        if pr is not None and not self._cond_operand_covers(
                getattr(node, "_lis_for_cond", None), pr.part.text):
            xf.emits[0].probes = [pr]
        if tag == "forincr":
            xf.break_before = True
            xf.emits[0].indent = 4
        return xf

    _ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}

    def _make_operator_stmt(self, node: "C.Cursor", sp: str, hoist: bool, ctr0: int):
        op = sp[len("operator"):]
        ch = _children(node)
        # operands in source order, minus the operator ref and unwritten children
        operands = sorted((c for c in ch
                           if (_unwrap(c).spelling or "") != sp
                           and c.extent.start.offset < c.extent.end.offset),
                          key=lambda c: c.extent.start.offset)
        store_like = op in self._ASSIGN_OPS
        if not store_like or len(operands) != 2 or not hoist:
            xf = self._atomic_xform(node, op if store_like else sp, assign=store_like)
            if store_like:
                # an overloaded operator= result is not the stored object
                xf.emits[0].probe_ok = False
            return xf
        lhs, rhs = operands
        erhs, rt = self.tr(rhs, False)
        if self._ctr == ctr0:
            return self._atomic_xform(node, op, assign=True)
        if op == "=":
            self._set_alias(erhs, rt, " ".join(self.text(lhs).split()))
        # Never store-probed: only builtin assignment guarantees result == stored object.
        return erhs + [_Emit(f"{self.text(lhs)} {op} {rt};",
                             self._mk_part(op, "", lhs, dtype=self._dtype_of(lhs), assign=True))]

    def _make_ifhoist(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int) -> Optional[_StmtXform]:
        start = node.extent.start.offset
        ch = _children(node)
        if len(ch) < 2 or not _kind_is_expression(ch[0]):
            return None
        cond, then = ch[0], ch[1]
        ce = cond.extent.end.offset
        between = self.src[ce:then.extent.start.offset]
        # constexpr or other if prefixes keep their discarded-branch semantics
        lead = self.src[start + 2:cond.extent.start.offset]
        if not (hoist and self.src[start:start + 2] == b"if"
                and re.fullmatch(rb"\s*\(\s*", lead)
                and re.fullmatch(rb"\s*\)\s*", between)):
            return self._atomic_xform(cond, "if", cond=True)
        emits, ct = self.tr(cond, False)
        if self._ctr == ctr0:
            # nothing hoisted: `ct` may carry composition parens (`if ((a == b))`)
            return self._atomic_xform(cond, "if", cond=True)
        emits.append(_Emit(f"if ({ct}", self._mk_part("if", "", cond, cond=True)))
        return _StmtXform(start=start, end=ce, indent=self._indent_of(start), emits=emits)

    # Asm input constraints whose operand may move into a typed temp: register classes only
    # ("n"/"i" need a constant expression, "m" and unknowns stay verbatim).
    _ASM_REG_CONSTRAINTS = frozenset("rlfdhc")

    def _asm_operands(self, node: "C.Cursor"):
        """``[(section, constraint, expr)]`` in source order (section 0 = outputs, 1 = inputs)
        for a plain ``asm [volatile] (tmpl : outs : ins : ...)``, else None."""
        try:
            toks = list(node.get_tokens())
        except Exception:
            return None
        if not toks or toks[0].spelling != "asm":
            return None
        exprs = [c for c in _children(node) if _kind_is_expression(c)]
        by_start = {c.extent.start.offset: c for c in exprs}
        depth = 0                    # an operand's own parentheses are depth 2 and deeper
        section = -1                 # -1 = template, 0 = outputs, 1 = inputs...
        out = []
        for i, t in enumerate(toks):
            sp = t.spelling
            if sp == "(" and depth == 1 and section in (0, 1):
                # an operand's "( expr )": constraint strings precede it
                j = i
                while j > 0 and toks[j - 1].spelling.startswith('"'):
                    j -= 1
                c = by_start.get(toks[i + 1].extent.start.offset) if i + 1 < len(toks) else None
                if j == i or c is None:
                    return None
                out.append((section, "".join(k.spelling.strip('"') for k in toks[j:i]), c))
            if sp == "(":
                depth += 1
            elif sp == ")":
                depth -= 1
                if depth == 0:
                    break
            elif sp == ":" and depth == 1:
                section += 1
            elif sp == "::" and depth == 1:
                section += 2             # `asm(tmpl :: inputs)` lexes as one token
        return out if len(out) == len(exprs) else None

    def _make_asm(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int):
        """Split an inline PTX statement's register inputs when its operand layout is
        understood, and lay the statement out one template line and one operand per line
        (asm_lines.asm_layout), each its own Part inside the statement's, so the split build's
        PTX line edit can give each instruction and operand its rows
        (docs/INLINE_PTX_LINEINFO.md). The asm string NVVM reads, the constraints and the
        outputs stay as written."""
        start = node.extent.start.offset
        end = self._stmt_end(node)
        ops = self._asm_operands(node) if hoist else None
        if ops is None:
            return self._atomic_xform(node, "asm")
        emits: List[_Emit] = []
        repl: List[Tuple[int, int, str]] = []
        barrier = False
        for section, cons, expr in ops:
            if section != 1 or barrier:
                continue                            # outputs stay lvalues
            letters = set(cons) - set("0123456789%&?!*#")
            if not letters or not letters <= self._ASM_REG_CONSTRAINTS \
                    or self._order_trivial(expr) or not _is_scalar(expr):
                barrier = not self._order_trivial(expr)
                continue
            ea, at = self.tr(expr, False)
            if ea:
                emits += ea
                repl.append((expr.extent.start.offset, expr.extent.end.offset, at))
            else:
                barrier = True
        if self._ctr == ctr0:
            emits, repl = [], []
        # Inline SASS's generated asm (a marked twin's lane mask and marker stores) keeps its
        # text: the glue lines are the rewriter's layout, not this one's
        layout = None if not self.lay_out_asm or on_inline_sass_glue_line(self.src, start) else \
            asm_lines.asm_layout(self.src, start, end, tuple(sorted(repl)))
        # one template line and no operand: nothing on a line of its own to tell apart
        if layout is not None and sum(p.kind in _ASM_PIECE_OPS for p in layout) > 1:
            stmt = self._mk_part("asm", "", node)
            for piece in layout:
                part = stmt if piece.kind == "head" else \
                    self._span_part(_ASM_PIECE_OPS[piece.kind], *piece.span) \
                    if piece.kind in _ASM_PIECE_OPS else None
                emits.append(_Emit(piece.code, part))
            return emits
        if not repl:
            return self._atomic_xform(node, "asm")
        pieces = []
        cur = start
        for a, b, txt in sorted(repl):
            pieces.append(self.src[cur:a].decode("utf-8", "replace"))
            pieces.append(txt)
            cur = b
        pieces.append(self.src[cur:end].decode("utf-8", "replace"))
        code = "".join(pieces)
        return emits + [_Emit(code, self._mk_part("asm", "", node))]

    def _make_forinit(self, tag: str, node: "C.Cursor", hoist: bool, ctr0: int) -> Optional[_StmtXform]:
        """Hoist a for-init's sub-expressions before the loop (evaluated once); the
        declaration stays in the header."""
        start = node.extent.start.offset
        init, _, _ = _for_header(node)
        if init is None:
            return None
        hoist = hoist and not getattr(node, "_lis_no_hoist", False)   # else not a block child
        got = self._decl_init(init) if hoist and safe_kind(init) == "DECL_STMT" else None
        if got is not None:
            head = self.src[start:init.extent.start.offset].decode("utf-8", "replace")
            emits = self._hoist_decl(got[0], got[1], ctr0, head + got[2])
            if emits is not None:
                return _StmtXform(start=start, end=self._stmt_end(init),
                                  indent=self._indent_of(start), emits=emits)
        is_decl = safe_kind(init) == "DECL_STMT"
        # A non-declaration init is labelled a store even when it is a bare call; kept as is.
        return self._atomic_xform(init, "=", decl=is_decl, assign=not is_decl)

    #: the maker of each target tag (split_collect._walk_collect names the tags)
    _XFORM_BY_TAG = {
        "decl": _xf_decl, "assign": _xf_assign, "compound": _xf_compound, "call": _xf_call,
        "return": _xf_return, "opaque": _xf_opaque, "flow": _xf_flow,
        # a value temp in a reference-returning function would dangle
        "return_ref": lambda self, tag, node, hoist, ctr0: self._atomic_xform(node, "return"),
        "exprstmt": lambda self, tag, node, hoist, ctr0: self._atomic_xform(node),
        "cond": _xf_cond, "forcond": _xf_cond, "whilecond": _xf_cond,
        "incr": _xf_incr, "forincr": _xf_incr,
        "ifhoist": _make_ifhoist, "asm": _make_asm, "forinit": _make_forinit,
    }
