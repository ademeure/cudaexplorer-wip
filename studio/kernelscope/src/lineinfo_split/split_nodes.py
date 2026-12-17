"""Splitter building blocks: cursor and type predicates, the emit data model, escape analysis."""
from __future__ import annotations

import bisect
import collections
import contextlib
import dataclasses
import os
import re
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import clang.cindex as C

from .clang_setup import fast_children as _fast_children


class OpaqueStatement(Exception):
    """A node inside a statement cannot be modeled reliably: the statement degrades to a
    tracked-verbatim Part with a note."""


class UnknownNodeKind(OpaqueStatement):
    """A cursor kind id the clang bindings cannot map (system libclang newer than the bindings)."""


class UnreliableExtent(OpaqueStatement):
    """A sub-expression's extent escapes its statement (usually a macro expansion)."""


def safe_kind(n) -> str:
    try:
        return n.kind.name
    except ValueError:
        return ""


# libclang's clang_isExpression / clang_isStatement answers by cursor kind id: they depend on
# the kind alone, and the split asks them for nearly every node it visits
_IS_EXPRESSION: dict = {}
_IS_STATEMENT: dict = {}


def _kind_test(n, memo: dict, test) -> bool:
    k = getattr(n, "_kind_id", None)
    hit = memo.get(k) if k is not None else None
    if hit is not None:
        return hit
    try:
        hit = bool(test(n.kind))
    except ValueError:
        hit = False
    if k is not None:
        memo[k] = hit
    return hit


def _kind_is_expression(n) -> bool:
    return _kind_test(n, _IS_EXPRESSION, C.CursorKind.is_expression)


def _kind_is_statement(n) -> bool:
    return _kind_test(n, _IS_STATEMENT, C.CursorKind.is_statement)


@dataclass
class Part:
    """Provenance of one generated output line."""

    out_line: int           # 1-based physical line in the split output file
    op: str                 # operator spelling, or function name for calls
    temp: str               # temporary name, or '' for the result line
    # range in the ORIGINAL source file:
    start_off: int
    end_off: int
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    text: str               # original sub-expression text
    # operator-token range for combine ops; the full range otherwise
    op_start_off: int
    op_end_off: int
    logical_line: int = 0   # the #line value the SASS line table reports
    # Project-relative path (basename for single-file splits). SASS<->part matching keys on
    # (basename(file), logical_line) because nvdisasm reports basenames.
    file: str = ""
    dtype: str = ""         # clang-spelled type; "" when not reliably known (never guessed)
    # The declared name this temp is stored into unmodified on the same statement
    # (`float denom = t3;` -> "denom"). Never inferred across statements.
    alias: str = ""
    # Instrument-only probe role ("operand" or "incr"); trace<->artifact joins must skip
    # these parts since the verified split never has them.
    probe: str = ""
    # Instrument-only: why a call of the traced code has no probe, where the split says why, else "".
    not_recorded: str = ""
    # Exact facts read off the clang node at the emit site, serialized only when True.
    arith: bool = False   # arithmetic/bitwise combination of operands; regmap's contracted rule keys on it
    load: bool = False    # memory read (subscript / deref)
    cast: bool = False
    cond: bool = False    # branch condition
    assign: bool = False  # assigns to an existing lvalue
    decl: bool = False    # declares a variable
    # Split-time only (never serialized): this temp merely forwards a value produced at
    # another level (a whole-call result, a no-op unary plus, a bare-read hoist). The
    # inline-helper gate keys on it.
    fwd: bool = False

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("dtype", "alias", "probe", "not_recorded",
                  "arith", "load", "cast", "cond", "assign", "decl"):
            if not d[k]:
                del d[k]
        del d["fwd"]
        return d


@dataclass
class _Probe:
    """Instrument-only in-place probe attached to an atomic (verbatim) emit."""
    rel_start: int
    rel_end: int
    part: Part
    mode: str = "wrap"


@dataclass
class _RoundedCopy:
    """Instrument mode only: what a probe of a floating-point product takes instead of the
    product itself, ``__lis_rn_mul(lhs, rhs)`` (runtime/lis_probe.cuh), a correctly rounded
    multiply the compiler never fuses into an add (Splitter._probe_product). ``lhs`` and ``rhs``
    are operand texts, renumbered with the code, ``ctype`` is the product's type (float or
    double), and ``bind`` evaluates each flagged operand once, into a ``ctype`` local of its own,
    before the product, so the copy never evaluates it again."""
    lhs: str
    rhs: str
    ctype: str
    bind: Tuple[bool, bool] = (False, False)


@dataclass
class _Emit:
    code: str
    part: Optional[Part]
    indent: int = 0   # extra spaces (nested if/else blocks)
    # Instrument mode may wrap this emit in place in a __lis_probe: built-in scalar inline
    # conditions (probing a class-typed one would copy the object) and stores, except a plain
    # `=` of the statement's own temp (already visible through that temp's probe).
    probe_ok: bool = False
    probes: List["_Probe"] = field(default_factory=list)
    # Replaces the default scaffold comment. Holds only source text, never a temp name, so
    # renumbering never touches it.
    comment: Optional[str] = None
    # Instrument mode only. A probe is a use of the value it takes, and nvcc fuses a product
    # into the add that consumes it only while the product has no other use, so a probe of a
    # value that may be an unfused product would change how the kernel rounds
    # (Splitter._probe_product). ``product`` gives a product temp's probe a rounded copy, and
    # ``no_probe`` leaves a temp unprobed. ``not_recorded`` is a call's Part.not_recorded.
    product: Optional[_RoundedCopy] = None
    no_probe: bool = False
    not_recorded: str = ""


@dataclass
class _StmtXform:
    start: int
    end: int            # just past the terminating ';'
    indent: str
    emits: List[_Emit]
    # The emitted code is the original text (tracking-only Part): no #line machinery.
    atomic: bool = False
    # Multi-line loop headers: break the physical line around this xform so the for/while
    # cond and incr get their own line and their own SASS attribution.
    break_before: bool = False
    break_after: bool = False
    # Brace-less control body (`for (...) acc += f(x);`): wrap in `{ ... }` so hoisted temps
    # get a scope. Never set on an atomic xform.
    wrap: bool = False
    # The global target this transform was built for, and the rewrite classes the split search
    # reads off it (split_emit.classify_xform), () for a tracking-only transform. _apply_xforms
    # sets both after the cache round trip, so a transform banked before these fields existed
    # reads the class defaults and is classified again.
    target: int = -1
    classes: Tuple[str, ...] = ()
    # Instrument mode only: the statement as written, which instrument mode emits instead of
    # this split because the split would change what the traced kernel does (a class
    # temporary's lifetime, a dependent type's copy; Splitter._with_traced_form). The verified
    # split uses this transform, whose SASS a build checks.
    instrumented: Optional["_StmtXform"] = None

    def unprobed(self) -> "_StmtXform":
        """No probe on any emit (a directive-spanning or unparsed statement)."""
        for em in self.emits:
            em.probe_ok = False
            em.probes = []
        if self.instrumented is not None:
            self.instrumented.unprobed()
        return self


_SCALAR_KINDS = {
    "BOOL", "CHAR_U", "UCHAR", "CHAR16", "CHAR32", "USHORT", "UINT", "ULONG",
    "ULONGLONG", "UINT128", "CHAR_S", "SCHAR", "WCHAR", "SHORT", "INT", "LONG",
    "LONGLONG", "INT128", "FLOAT", "DOUBLE", "LONGDOUBLE", "FLOAT128",
    "HALF", "FLOAT16", "POINTER", "ENUM", "NULLPTR",
}

_LEAF_KINDS = {
    "DECL_REF_EXPR", "INTEGER_LITERAL", "FLOATING_LITERAL", "CHARACTER_LITERAL",
    "STRING_LITERAL", "IMAGINARY_LITERAL", "CXX_BOOL_LITERAL_EXPR",
    "CXX_NULL_PTR_LITERAL_EXPR", "GNU_NULL_EXPR", "MEMBER_REF_EXPR",
}

_CAST_KINDS = {
    "CSTYLE_CAST_EXPR", "CXX_STATIC_CAST_EXPR", "CXX_REINTERPRET_CAST_EXPR",
    "CXX_CONST_CAST_EXPR", "CXX_DYNAMIC_CAST_EXPR", "CXX_FUNCTIONAL_CAST_EXPR",
}


# An expression is pure iff every node is positively recognized below; anything unknown
# is impure.
_PURE_LITERAL_KINDS = {
    "INTEGER_LITERAL", "FLOATING_LITERAL", "CHARACTER_LITERAL",
    "IMAGINARY_LITERAL", "CXX_BOOL_LITERAL_EXPR", "CXX_NULL_PTR_LITERAL_EXPR",
    "GNU_NULL_EXPR",
}

_PURE_BINOPS = {
    "*", "+", "-", "/", "%", "<<", ">>", "&", "|", "^",
    "<", ">", "<=", ">=", "==", "!=", "&&", "||",
}

_PURE_UNOPS = {"-", "+", "!", "~"}


# Combination operators only (drives Part.arith); comparisons and &&/|| produce predicates.
_ARITH_BINOPS = {"*", "+", "-", "/", "%", "<<", ">>", "&", "|", "^"}

_ATOMIC_OPERAND = re.compile(r"^[A-Za-z_]\w*$|^[0-9][\w.]*$")

_BUILTIN_VAR_READ = re.compile(r"^(threadIdx|blockIdx|blockDim|gridDim)\.[xyz]$")


def _paren_operand(text: str) -> str:
    t = text.strip()
    if _ATOMIC_OPERAND.match(t):
        return t
    if t.startswith("(") and t.endswith(")"):
        depth = 0
        for i, c in enumerate(t):
            depth += (c == "(") - (c == ")")
            if depth == 0 and i < len(t) - 1:
                break
        else:
            return t
    return f"({t})"


def _children(n: "C.Cursor") -> List["C.Cursor"]:
    """``n``'s direct children in ``get_children`` order, through one libclang visit without the
    two binding calls per child that ``get_children`` adds (clang_setup.fast_children)."""
    try:
        return _fast_children(n)
    except Exception:
        # a test's stand-in cursor, or a child the stock walk refuses: it says why
        return list(n.get_children())


def _unwrap(n: "C.Cursor") -> "C.Cursor":
    """Descend through transparent glue: implicit casts, parens, and implicit constructor
    calls exposed as a CALL_EXPR whose sole child spans the whole node."""
    while True:
        k = safe_kind(n)
        if k not in ("UNEXPOSED_EXPR", "PAREN_EXPR", "CALL_EXPR"):
            return n
        ch = _children(n)
        if len(ch) != 1 or (k == "CALL_EXPR" and not (
                ch[0].extent.start.offset == n.extent.start.offset
                and ch[0].extent.end.offset == n.extent.end.offset)):
            return n
        n = ch[0]


def _strip_parens(n: "C.Cursor") -> Optional["C.Cursor"]:
    """``n`` below its single-child UNEXPOSED/PAREN wrappers (implicit-ctor calls kept, unlike
    _unwrap: one is a user-defined conversion), or None when a wrapper has several children."""
    while safe_kind(n) in ("UNEXPOSED_EXPR", "PAREN_EXPR"):
        ch = _children(n)
        if len(ch) != 1:
            return None
        n = ch[0]
    return n


def _volatile(n: "C.Cursor") -> bool:
    """A volatile-qualified type (an access has an observable count); unreadable counts as
    volatile."""
    try:
        return n.type.is_volatile_qualified() or n.type.get_canonical().is_volatile_qualified()
    except Exception:
        return True


def _canonical_kind(n: "C.Cursor") -> str:
    """The kind name of ``n``'s canonical type; "" when unreadable."""
    try:
        return n.type.get_canonical().kind.name
    except Exception:
        return ""


def _is_scalar(n: "C.Cursor") -> bool:
    return _canonical_kind(n) in _SCALAR_KINDS


#: canonical kinds of the builtin floating-point types
_FLOAT_KINDS = {"FLOAT", "DOUBLE", "LONGDOUBLE", "FLOAT128", "HALF", "FLOAT16"}
#: CUDA's half-precision structs, whose products ptxas can fuse into an add as well
_FLOAT_RECORDS = {"__half", "__half2", "__nv_bfloat16", "__nv_bfloat162"}


def _is_floating(n: "C.Cursor") -> bool:
    """A floating-point value (a builtin type or one of CUDA's half-precision structs); a
    dependent or unreadable type counts, since an instantiation may be one."""
    try:
        t = n.type.get_canonical()
        kind = t.kind.name
        if kind in _FLOAT_KINDS or kind in ("DEPENDENT", "UNEXPOSED"):
            return True
        name = t.spelling.replace("const ", "").replace("volatile ", "").replace("struct ", "")
        return kind == "RECORD" and name.strip() in _FLOAT_RECORDS
    except Exception:
        return True


def _void_type(n: "C.Cursor") -> bool:
    return _canonical_kind(n) == "VOID"


_ESCAPE_ALL_KINDS = {"GCC_ASM_STMT", "ASM_STMT", "LAMBDA_EXPR"}

_VAR_ATTR_KINDS = {"CUDASHARED_ATTR", "CUDACONSTANT_ATTR", "CUDADEVICE_ATTR", "ANNOTATE_ATTR"}


# Any other text between a UNARY_OPERATOR and its operand (usually a macro) may be `++` or
# `&`; an unlisted spelling only costs a kept hoist.
_UNARY_PRE_OPS = {"+", "-", "!", "~", "*", "&", "++", "--",
                  "not", "compl", "__real__", "__imag__"}

_UNARY_POST_OPS = {"++", "--"}


# Comments survive into sliced operator text (`! /*why*/ x`).
_SLICE_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


# Plain `=` is a BINARY_OPERATOR too, so any spelling not listed, "" included, may write.
_NONWRITING_BINOPS = {"*", "/", "%", "+", "-", "<<", ">>", "<", "<=", ">",
                      ">=", "==", "!=", "&", "^", "|", "&&", "||", ",",
                      ".*", "->*"}

_REF_TYPE_KINDS = ("LVALUEREFERENCE", "RVALUEREFERENCE")

_ARRAY_TYPE_KINDS = ("CONSTANTARRAY", "INCOMPLETEARRAY", "VARIABLEARRAY",
                     "DEPENDENTSIZEDARRAY")


def _unary_spelling(node: "C.Cursor", src: bytes) -> Optional[Tuple[str, str]]:
    """``(pre, post)`` when the operator text is a recognised unary spelling on exactly one
    side; None means it could be anything, ``++`` and ``&`` included."""
    try:
        pre, post = _unary_ops(node, src)
        pre = _SLICE_COMMENT.sub("", pre).strip()
        post = _SLICE_COMMENT.sub("", post).strip()
    except Exception:
        return None
    if pre and not post:
        return (pre, "") if pre in _UNARY_PRE_OPS else None
    if post and not pre:
        return ("", post) if post in _UNARY_POST_OPS else None
    return None


class _TypeWatch(threading.local):
    flags: Optional[list] = None


_TYPE_WATCH = _TypeWatch()


@contextlib.contextmanager
def watched_types():
    """Note whether an answer derived inside reads a record type whose completeness a later part
    of the unit can change (the list it yields is then non-empty): splitter._CollectReuse never
    reuses such an answer, since libclang answers for the finished unit."""
    prev = _TYPE_WATCH.flags
    flags = _TYPE_WATCH.flags = []
    try:
        yield flags
    finally:
        _TYPE_WATCH.flags = prev


def _watch_record(d) -> None:
    """A record type read under watched_types: one not defined (yet), or a template
    specialization or a member of one (instantiated where the unit first needs it complete,
    which may come after the code asking), can still change."""
    flags = _TYPE_WATCH.flags
    if flags is None or flags:
        return
    try:
        if d is None or not d.is_definition():
            flags.append(True)
            return
        p = d
        for _ in range(32):
            k = safe_kind(p)
            if k in ("TRANSLATION_UNIT", "NAMESPACE", "LINKAGE_SPEC"):
                return
            if (k in ("CLASS_TEMPLATE", "CLASS_TEMPLATE_PARTIAL_SPECIALIZATION")
                    or p.get_num_template_arguments() >= 0):
                break
            p = p.semantic_parent
            if p is None:
                return
        flags.append(True)
    except Exception:
        flags.append(True)


def _memo_hit(cache: dict, key):
    """``cache[key]``, replaying into the current watch what deriving it read: a memo outlives
    the watched answer that filled it (Splitter._copyable serves every statement of a file), so a
    hit must flag what the derivation flagged. An answer derived unwatched counts as flagged."""
    hit = cache.get(key)
    if hit is not None:
        flags = _TYPE_WATCH.flags
        if flags is not None and not flags and cache.get(("watched", key), True):
            flags.append(True)
    return hit


def _memo_derive(cache: dict, key, derive):
    """``derive()`` under a watch of its own, noted beside ``cache[key]`` for _memo_hit, and
    passed on to the current watch."""
    outer = _TYPE_WATCH.flags
    inner = _TYPE_WATCH.flags = [] if outer is not None else None
    try:
        res = derive()
    finally:
        _TYPE_WATCH.flags = outer
    if outer is not None:
        cache[("watched", key)] = bool(inner)
        if inner and not outer:
            outer.append(True)
    cache[key] = res
    return res


def _type_may_hold_reference(t, cache: dict, depth: int = 0) -> bool:
    """Can a value of type ``t`` alias other storage (a reference, or an aggregate with a
    reference member at any depth)? Unresolvable answers True."""
    try:
        if t is None:
            return True
        c = t.get_canonical()
        k = c.kind.name
        if k in _REF_TYPE_KINDS:
            return True
        if k in _SCALAR_KINDS or k == "VOID":
            return False               # a pointer needs an `&` we already see
        if depth > 6:
            return True
        if k in _ARRAY_TYPE_KINDS:
            return _type_may_hold_reference(c.get_array_element_type(), cache, depth + 1)
        if k != "RECORD":
            return True
        d = c.get_declaration()
        _watch_record(d)
        if d is None or not d.is_definition():
            return True
        # Keyed on the definition, not the spelling: sibling scopes can each define a local
        # `struct R`, and a header included twice gives two types at one offset.
        loc = d.location
        key = (c.spelling, loc.file.name if loc.file is not None else None, loc.offset, d.hash)
        hit = _memo_hit(cache, key)
        if hit is not None:
            return hit
        cache[key] = True              # cycle guard

        def derive() -> bool:
            # Members come from the type: an anonymous struct member is a nested STRUCT_DECL
            # with no FIELD_DECL, so walking children would miss its reference.
            fields = list(c.get_fields())
            res = any(_type_may_hold_reference(f.type, cache, depth + 1) for f in fields)
            if not res:
                # bases come from the declaration (get_fields omits them); an unnameable member
                # may be anything
                kids = [(ch, safe_kind(ch)) for ch in d.get_children()]
                res = any(not ck or ck == "CXX_BASE_SPECIFIER"
                          and _type_may_hold_reference(ch.type, cache, depth + 1)
                          for ch, ck in kids)
                # Nothing enumerable: a synthesized template specialization looks like an
                # empty struct, so answer for the dangerous case.
                res = res or not fields and all(ck != "CXX_BASE_SPECIFIER" for _ch, ck in kids)
            return res
        return _memo_derive(cache, key, derive)
    except Exception:
        return True


# A record whose copy is compiler-generated (no user copy/move/destructor, nothing virtual,
# no reference or volatile member, recursively) copies with no observable effect, so a
# temp may name it like a float. This matters because __nv_bfloat16 is a struct.
_RECORD_COPY_DEPTH = 6


def _record_value_copyable(t, cache: dict, depth: int = 0) -> bool:
    try:
        if t is None:
            return False
        c = t.get_canonical()
        if c.kind.name != "RECORD":
            return False
        if t.is_volatile_qualified() or c.is_volatile_qualified():
            return False               # a copy changes the access count
        if depth > _RECORD_COPY_DEPTH:
            return False
        d = c.get_declaration()
        _watch_record(d)
        if d is None or not d.is_definition():
            return False
        loc = d.location
        # The depth is part of the key: an answer cut short by the depth limit differs from one
        # asked nearer the top, and a memo shared by every statement of a file must answer the
        # same whichever statement asked first (a banked transform asks nothing).
        key = (c.spelling, loc.file.name if loc.file is not None else None, loc.offset, d.hash,
               depth)
        hit = _memo_hit(cache, key)
        if hit is not None:
            return hit
        cache[key] = False             # cycle guard

        def derive() -> bool:
            if d.is_abstract_record():
                return False
            kids = [(ch, safe_kind(ch)) for ch in d.get_children()]
            ok = all(ck and _member_keeps_copy_plain(ch, ck)
                     and (ck != "CXX_BASE_SPECIFIER"
                          or _record_value_copyable(ch.type, cache, depth + 1))
                     for ch, ck in kids)
            fields = list(c.get_fields()) if ok else []
            # nothing enumerable (see _type_may_hold_reference) is never copyable
            return ok and bool(fields or any(ck == "CXX_BASE_SPECIFIER" for _ch, ck in kids)) \
                and all(_field_copies_plain(f.type, cache, depth) for f in fields)
        return _memo_derive(cache, key, derive)
    except Exception:
        return False


def _field_copies_plain(ft, cache: dict, depth: int) -> bool:
    """A member of type ``ft`` copies with no effect: a scalar or a copyable record, or an
    array of them. Never a volatile one: the generated copy reads it, which the original may
    never have done (an added observable access). The array's own type carries its element's
    volatile; the element type libclang returns does not."""
    fc = ft.get_canonical() if ft is not None else None
    if fc is None or ft.is_volatile_qualified() or fc.is_volatile_qualified():
        return False
    for _ in range(_RECORD_COPY_DEPTH):
        if fc.kind.name not in _ARRAY_TYPE_KINDS:
            break
        fc = fc.get_array_element_type()
    else:
        return False                   # nesting deeper than we walk
    fk = fc.kind.name
    # anything else is a reference, opaque or unnameable
    return fk in _SCALAR_KINDS or fk == "VOID" or (
        fk == "RECORD" and _record_value_copyable(fc, cache, depth + 1))


def _member_keeps_copy_plain(ch: "C.Cursor", ck: str) -> bool:
    """False for a member that gives a record's copy an effect: anything virtual, or a
    user-written or deleted copy/move constructor, copy/move assignment or destructor (one
    can do anything; a deleted one makes the copy illegal)."""
    if ck == "CXX_METHOD" and (ch.is_virtual_method() or ch.is_pure_virtual_method()):
        return False
    special = (ck == "DESTRUCTOR"
               or ck == "CONSTRUCTOR" and (ch.is_copy_constructor() or ch.is_move_constructor())
               or ck == "CXX_METHOD" and (ch.is_copy_assignment_operator_method()
                                          or ch.is_move_assignment_operator_method()))
    return not special or (not ch.is_deleted_method() and ch.is_default_method())


# Operators an unresolved-overload CALL_EXPR may be recomposed as. Assignment, comma and
# &&/|| are absent: plain `lhs OP rhs` would not preserve their sequencing.
_COMPOSABLE_BINOPS = frozenset("+ - * / % << >> & | ^ < > <= >= == !=".split())

_COMPOUND_ASSIGN_OPS = frozenset("+= -= *= /= %= &= |= ^= <<= >>=".split())


# Every spelling a binary operator can have; anything else between operands (a `#` from a
# crossed preprocessor line) is not the operator.
_BINOP_SPELLINGS = frozenset(
    "+ - * / % << >> & | ^ < > <= >= == != && || , = += -= *= /= %= &= |= ^= "
    "<<= >>= ->* .*".split())


def _is_dependent(n: "C.Cursor") -> bool:
    try:
        t = n.type
        return (t.spelling in ("<dependent type>", "<overloaded function type>")
                or t.get_canonical().kind.name in ("DEPENDENT", "UNEXPOSED"))
    except Exception:
        return False


def _array_element_type(n: "C.Cursor"):
    try:
        c = n.type.get_canonical()
        return c.get_array_element_type() if c.kind.name in _ARRAY_TYPE_KINDS else None
    except Exception:
        return None


def _tokens_between(tu, f, lo: int, hi: int) -> list:
    if tu is None or f is None or hi <= lo:
        return []
    a = C.SourceLocation.from_offset(tu, f, lo)
    b = C.SourceLocation.from_offset(tu, f, hi)
    return [t for t in tu.get_tokens(extent=C.SourceRange.from_locations(a, b))
            if t.extent.start.offset < hi]


@dataclass
class _FileLex:
    """One whole-file clang lex: comment and literal extents in order (``blanks``, as far as the
    lex got) and identifier start offsets by spelling (``uses``, None when any step failed)."""
    src: bytes
    blanks: List[Tuple[int, int]]
    uses: Optional[dict]
    masked: Optional[bytes] = None


# Completed lexes by (lex key, file name), across the translation units of one argument list:
# clang's raw lexer reads only a file's bytes and the language options, so a header's lex from the
# previous build holds while its bytes do. They hold bytes and offsets only, never a clang handle.
_LEX_ACROSS: "collections.OrderedDict[tuple, _FileLex]" = collections.OrderedDict()
_LEX_ACROSS_MAX = 64
_LEX_ACROSS_LOCK = threading.Lock()          # builds of several lanes may share a process


def _lex_file(tu, f, src: bytes) -> _FileLex:
    """The lex of ``f`` (whose bytes are ``src``), kept on the translation unit per file name
    once it completed, while the bytes stay the same: the identifier use table and every
    inline-helper probe's masked source read the same tokens, and the main file of a big kernel
    is ~0.3 s to lex. A unit with a lex key (clang_setup.lex_key) also reuses an earlier unit's
    lex of the same bytes."""
    memo = getattr(tu, "_lis_file_lex", None)
    if memo is None:
        memo = {}
        try:
            tu._lis_file_lex = memo
        except Exception:
            pass
    name = getattr(f, "name", None)
    hit = memo.get(name)
    if hit is not None and hit.src == src:
        return hit
    across = None
    lex_key = getattr(tu, "_lis_lex_key", None)       # clang_setup.lex_key, without the import
    if lex_key is not None and name is not None:
        across = (lex_key, name)
        with _LEX_ACROSS_LOCK:
            hit = _LEX_ACROSS.get(across)
            if hit is not None and hit.src == src:
                _LEX_ACROSS.move_to_end(across)
            else:
                hit = None
        if hit is not None:
            memo[name] = hit
            return hit
    blanks: List[Tuple[int, int]] = []
    uses: Optional[dict] = {}
    try:
        for t in _tokens_between(tu, f, 0, len(src)):
            k = t.kind
            if k == C.TokenKind.IDENTIFIER:
                if uses is not None:
                    try:
                        uses.setdefault(t.spelling, []).append(t.extent.start.offset)
                    except Exception:
                        uses = None
            elif k in (C.TokenKind.COMMENT, C.TokenKind.LITERAL):
                blanks.append((t.extent.start.offset, t.extent.end.offset))
    except Exception:
        uses = None
    lex = _FileLex(src, blanks, uses)
    if uses is not None:
        # a failed lex is not kept: the next caller lexes again, as each Splitter used to
        memo[name] = lex
        if across is not None:
            with _LEX_ACROSS_LOCK:
                _LEX_ACROSS[across] = lex
                _LEX_ACROSS.move_to_end(across)
                while len(_LEX_ACROSS) > _LEX_ACROSS_MAX:
                    _LEX_ACROSS.popitem(last=False)
    return lex


def _mark_decl(d, out: set, rp_cache: dict) -> bool:
    """Mark declaration ``d`` escaped; False when it cannot be keyed."""
    try:
        loc = d.canonical.location if d is not None else None
        if loc is None or loc.file is None:
            return False
        key = (_realpath_cached(loc.file.name, rp_cache), loc.offset)
    except Exception:
        return False
    out.add(key)
    return True


def _mark_decl_refs(n, out: set, rp_cache: dict) -> bool:
    """Mark every DECL_REF_EXPR under ``n`` escaped; False when one cannot be keyed."""
    ok = True
    for c in n.walk_preorder():
        if safe_kind(c) == "DECL_REF_EXPR":
            ok = _mark_decl(c.referenced, out, rp_cache) and ok
    return ok


def _root_decl_ref(n):
    """The DECL_REF an lvalue is rooted at (``&s.a[i].x`` -> ``s``), else None."""
    while True:
        k = safe_kind(n)
        if k == "DECL_REF_EXPR":
            return n
        if k in ("MEMBER_REF_EXPR", "ARRAY_SUBSCRIPT_EXPR", "PAREN_EXPR",
                 "UNEXPOSED_EXPR") or k in _CAST_KINDS:
            ch = _children(n)
            if ch:
                n = ch[0]
                continue
        return None


def _call_escape_marks(call, out: set, rp_cache: dict, tc: dict) -> bool:
    """Escape marks for one CALL_EXPR. With a usable prototype, only arguments whose
    parameter type can carry a reference, plus a member call's object; otherwise every
    decl-ref of every child. False = poison."""
    try:
        fn = call.referenced
        if fn is None:
            raise ValueError("unresolved callee")
        ft = fn.type.get_canonical()
        if ft.kind.name == "POINTER":
            ft = ft.get_pointee().get_canonical()
        if ft.kind.name != "FUNCTIONPROTO" or ft.is_function_variadic():
            raise ValueError("no usable prototype")
        args = list(call.get_arguments())
        ptypes = list(ft.argument_types())
        if not args and len(_children(call)) > 1:
            raise ValueError("argument enumeration failed")
        if len(args) > len(ptypes):
            raise ValueError("more arguments than parameters")
        ok = True
        for a, pt in zip(args, ptypes):
            if _type_may_hold_reference(pt, tc):
                ok = _mark_decl_refs(a, out, rp_cache) and ok
        if safe_kind(fn) in ("CXX_METHOD", "CONSTRUCTOR", "DESTRUCTOR", "CONVERSION_FUNCTION"):
            ch = _children(call)      # the implicit object arg is a reference
            if ch:
                ok = _mark_decl_refs(ch[0], out, rp_cache) and ok
        return ok
    except Exception:
        ok = True
        for c in _children(call):
            ok = _mark_decl_refs(c, out, rp_cache) and ok
        return ok


def _collect_escaped_locals(body, src: bytes, rp_cache: dict):
    """Decl keys of every local whose read may not be reordered; None when the analysis
    fails (never skip a hoist then)."""
    out: set = set()
    ok = True
    tc: dict = {}
    try:
        for n in body.walk_preorder():
            k = safe_kind(n)
            ops = _unary_spelling(n, src) if k == "UNARY_OPERATOR" else ()
            # Every local under an unknown node escapes; under a unary operator spelled
            # unrecognisably too (an address-of of any sub-object, `#define PTR(v) (&(v))`).
            # A reference binding escapes its initializer, as does an aggregate containing one
            # (`R box{x};`); a braced initializer for a reference-holding type binds it.
            if (not k or ops is None or k in _ESCAPE_ALL_KINDS
                    or k in ("VAR_DECL", "INIT_LIST_EXPR") and _type_may_hold_reference(n.type, tc)):
                ok = _mark_decl_refs(n, out, rp_cache) and ok
            elif ops and ops[0] == "&":
                ch = _children(n)
                r = _root_decl_ref(ch[0]) if ch else None
                if r is not None:
                    ok = _mark_decl(r.referenced, out, rp_cache) and ok
                elif ch:
                    ok = _mark_decl_refs(ch[0], out, rp_cache) and ok
            elif k == "CALL_EXPR":
                ok = _call_escape_marks(n, out, rp_cache, tc) and ok
    except Exception:
        return None
    return out if ok else None


FUNC_KINDS = {"FUNCTION_DECL", "CXX_METHOD", "FUNCTION_TEMPLATE", "CONVERSION_FUNCTION"}


def _realpath_cached(name: str, cache: dict) -> str:
    """``os.path.realpath`` memoized per walk (each miss is a chain of lstat calls)."""
    rp = cache.get(name)
    if rp is None:
        rp = cache[name] = os.path.realpath(name)
    return rp


def _for_header(node: "C.Cursor") -> Tuple[Optional["C.Cursor"], Optional["C.Cursor"], Optional["C.Cursor"]]:
    """``(init, cond, incr)`` of a FOR_STMT."""
    ch = _children(node)
    if not ch:
        return None, None, None
    body = ch[-1]
    paren = brace = 0
    semis: List[int] = []
    for tok in node.get_tokens():
        if tok.extent.start.offset >= body.extent.start.offset:
            break
        if tok.kind != C.TokenKind.PUNCTUATION:
            continue
        s = tok.spelling
        paren += (s == "(") - (s == ")")
        brace += (s == "{") - (s == "}")
        if s == ";" and paren == 1 and brace == 0:
            semis.append(tok.extent.start.offset)
    if len(semis) != 2:
        return None, None, None
    init = cond = incr = None
    for c in ch[:-1]:
        o = c.extent.start.offset
        if o < semis[0]:
            init = c
        elif o < semis[1]:
            cond = c
        else:
            incr = c
    return init, cond, incr


def _toplevel_assign(text: str) -> bool:
    """An assignment operator (``=``, ``+=``, ``<<=``; not comparisons) at bracket depth 0:
    tells a store from a statement macro (``STAMP(out[i] = x)`` is a call)."""
    depth = 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "=" and depth == 0:
            prev = text[i - 1] if i else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt == "=" or prev in "=!<>":
                # a comparison, unless <<= / >>=
                if not (prev in "<>" and i >= 2 and text[i - 2] == prev):
                    continue
            return True
    return False


# A physical line whose first non-blank character is `#`; a `#` after anything else (a
# string, a token paste in a macro body) does not match.
_DIRECTIVE_LINE = re.compile(rb"\n[ \t]*#")


def _crosses_directive(src: bytes, a: int, b: int) -> bool:
    if not (0 <= a < b <= len(src)):
        return False
    return _DIRECTIVE_LINE.search(src, a, b) is not None


def _macro_def_constexpr(cur: "C.Cursor", memo: dict) -> bool:
    """Is the macro this use names defined with ``constexpr`` / ``consteval``? Memoized per
    definition, since one specifier macro usually fronts every function in a file. Not per name:
    a name redefined between two uses would answer the second with the first definition, and so
    by which use happened to be asked first."""
    try:
        d = cur.get_definition()
        if d is None:
            return False
        loc = d.location
        key = (cur.spelling, loc.file.name if loc.file is not None else None, loc.offset)
    except Exception:
        return False
    hit = memo.get(key)
    if hit is None:
        try:
            hit = any(t.spelling in ("constexpr", "consteval") for t in d.get_tokens())
        except Exception:
            hit = False
        memo[key] = hit
    return hit


def constexpr_macro_probe(macro_index):
    """``probe(a, b)``: does a macro used in ``[a, b)`` expand to constexpr/consteval?
    ``macro_index()`` gives the file's ``{"cursors": {use offset: cursor}}``, read on the
    first call (the TU walk behind it is large)."""
    state: dict = {}
    memo: dict = {}                     # macro definition -> defined with constexpr

    def probe(a: int, b: int) -> bool:
        if "keys" not in state:
            state["cursors"] = macro_index()["cursors"]
            state["keys"] = sorted(state["cursors"])
        keys, cursors = state["keys"], state["cursors"]
        return any(_macro_def_constexpr(cursors[k], memo)
                   for k in keys[bisect.bisect_left(keys, a):bisect.bisect_left(keys, b)])
    return probe


def _unary_ops(node: "C.Cursor", src: bytes) -> Tuple[str, str]:
    """``(prefix_op, postfix_op)`` text of a UNARY_OPERATOR node."""
    ch = _children(node)
    if not ch:
        return "", ""
    e = node.extent
    ce = ch[0].extent
    pre = src[e.start.offset:ce.start.offset].decode("utf-8", "replace").strip()
    post = src[ce.end.offset:e.end.offset].decode("utf-8", "replace").strip()
    return pre, post
