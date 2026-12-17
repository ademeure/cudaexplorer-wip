"""``__clk__ { CUDA }``: the cycle count of plain CUDA code, printed or stored (docs/INLINE_SASS.md §24).

``__clk__ { body }`` prints the count alone, ``__clk__("text %d", i, v) { body }`` prints it after the text,
whose printf conversions fill from the names after it, and ``__clk__(clocks[i]) { body }`` writes it to the
lvalue and prints nothing. One lane of each warp prints, so a block in a loop prints one line per warp per
capture. ``__print_cycles__`` is the same block by its first name.

The rewriter makes the header line's ``{`` a generated ``__sass__`` block and the closing ``}`` another, and leaves
the body between them as written (a ``__sass__`` block, ``__trace__`` or ``__mark__`` inside it works as anywhere):

    open block   out(s), out(c)     MOV $c, RZ {S13 Y}; NOP {S1}; CS2R.32 $s, SR_CLOCKLO {S2, waits on every scoreboard}
    <the body>                      ptxas's own rows
    close block  in(s), inout(c)    NOP {S1}; CS2R.32 $c, SR_CLOCKLO {S15 Y}, each waiting on every scoreboard;
                                    c = c - D - s
    printf("text %u\\n", c)

The count is cycles(t)'s (cycles.py): from the body's first row's issue to its last row's, so the same code reads
the same count either way, apart from time the hardware adds after the last row, which this count keeps (below).
The close capture issues D cycles after the last row's issue less the start's: D is the open capture's stall plus
the stalls from the last body row to the close capture (the last row's and the close block's NOP's), which the
scheduler sets. Each capture issues behind a NOP, because a clock read issued one cycle after a stall-1 row that
waits on its operand reads reports the cycle without that wait, while every later row pays it, and one right after
an IMAD.HI or WIDE escapes the hold it puts on the next row (fip-followup, the first on RTX PRO 6000 and the second
on L4 at stall 1, docs/research/FORUM_ISSUE_RESULTS.md "A clock read right after a held row"). The start capture's
NOP is the open block's own, and the body's last row is ptxas's, which can be such a row. So the count leaves out
the last row's stall, as the basis says, but keeps any time the hardware adds after it: an operand wait, a hold, or
the wait for a variable-latency result, on which the NOP waits as the capture does. The proof takes the NOP as part
of the capture: D takes its cycle out on every path, and the window ends before it. So the driver patches twice
(driver._bracket_passes): the first pass learns each D from ``prove``, and the second builds with it, and ``prove``
then checks that the schedule kept it.

The count is live across the body, so ptxas gives it a register no body row touches: the close capture then
breaks no write-after-write floor with the body's last rows (a CS2R.32 needs up to 15 cycles after a fixed-latency
write of its register). The MOV that defines it is pinned 13 cycles ahead of the NOP, so even an empty body keeps
16 between the two writes; those cycles pass before the window opens. Each name in the header (``__clk__("text", x, y)``) passes through both blocks too,
``inout`` in the open one and ``in`` in the close one, so ptxas computes the body's work on it between them.

Each block compiles to its own marker loop, so ptxas schedules the body between two loops. ``prove`` then reads the
patched cubin's line table and refuses when a row of the body's lines lies outside the captures (a row inlined
from a call counts by any line of its inline chain, so a call in the body is the body's, and a body in an inlined
helper is found at the helper's lines), unless it runs between them in time, as ptxas's out-of-line path for a
warp that is not converged at a shuffle does (docs/INLINE_SASS.md §24).

ptxas may place a row that is not the body's between the two loops, such as the load of a kernel parameter
that only code after the block reads. Before the patch, ``windows`` reads ptxas's cubin and ``hoist_plan``
moves each such row to the front of the open block, ahead of the start capture, when that is safe by register
dependences: the row reads nothing a row it passes writes, writes nothing a row it passes reads or writes (the
open block's own rows included), and touches no memory but the read-only constant bank, no control flow and no
clock. The moved rows keep their order. The start capture waits on every scoreboard, so a moved load lands
before the window opens. A row between the captures that is not the body's never stops the build:
one the sweep finds dead goes when the shared junction fold permits its deletion. A row
that can neither move nor go stays as written, and the build says in one short note
that the count holds it, with about how many cycles it adds.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ..sasstext import base_opcode
from .errors import InlineSassError
from .manifest import BodyRow, Manifest
# any label, ptxas's internal subroutines' too: a CALL into one is a path that leaves the proof;
# _targets reads only the local ones as rows
from .matcher import _LABEL_REF_RE

__all__ = ["TOKEN", "ALIASES", "TOKENS", "SHAPE", "heading", "called", "OPEN_STALL", "CLOSE_STALL", "names", "open_rows", "close_rows", "pairs", "prove",
           "has_pairs", "adjusted", "basis_notes", "Window", "windows", "hoist_plan", "hoist_notes",
           "MOVABLE_ROOTS", "format_args"]

TOKEN = "__clk__"
#: the name the block had first, still read as the same block
ALIASES = ("__print_cycles__",)
TOKENS = (TOKEN, *ALIASES)
#: the block's forms, for a refusal that names them
SHAPE = f'{TOKEN} {{ CUDA }}, {TOKEN}("text", x, y) {{ CUDA }} or {TOKEN}(out[i]) {{ CUDA }}'
#: the open capture's stall: the body's first row issues this many cycles after the start sample
OPEN_STALL = 2
#: the close capture's stall: a CS2R.32 result is read no sooner than about 15 cycles later (cycles.END_STALL)
CLOSE_STALL = 15
#: the stall of the MOV that defines the count: with the NOP and the open capture it keeps CLOSE_STALL + 1
#: cycles between that write and the close capture's
COUNT_STALL = CLOSE_STALL - 1 - OPEN_STALL + 1
_WAIT_ALL = "B0,1,2,3,4,5"
#: the row the close capture issues behind (close_rows). It waits on every scoreboard as the capture does, so it
#: issues when the capture issued before it had one, and the capture issues 1 cycle later (otherwise
#: a capture whose wait on a load's result set its issue lost the NOP's cycle to D)
_CLOSE_NOP = f"{{S1 {_WAIT_ALL}}} NOP"
_CAPTURE_RE = re.compile(r"^CS2R\.32\s+R\d+\s*,\s*SR_CLOCKLO\b")
#: the close block's subtraction row, as close_rows writes it
_SUB_RE = re.compile(r"^IADD3 \$(?P<c>\w+), \$(?P=c), -0x(?P<n>[0-9a-f]+), RZ$")
#: a row that may transfer control: the issue-to-issue count needs a straight-line window. A WARPSYNC only waits
#: for lanes and jumps nowhere, so a body with one keeps its last row's stall
_TRANSFER_RE = re.compile(r"^(?:@!?U?P(?:T|\d+)\s+)?(?:BRA|BRX|BRXU|JMP|JMX|JMXU|CALL|RET|EXIT|BSSY|BSYNC|"
                          r"BREAK|KILL)\b")
#: the roots a row may have to move out of a window (hoist_plan): each computes registers from registers,
#: immediates and the constant bank, which is read-only while a kernel runs, and touches no other memory, no
#: control flow, no barrier and no clock
MOVABLE_ROOTS = frozenset((
    "LDC LDCU ULDC "
    "MOV MOV32I UMOV IADD3 IADD UIADD3 IMAD UIMAD IMUL LEA ULEA LOP3 ULOP3 SHF USHF SEL USEL ISETP UISETP "
    "PLOP3 UPLOP3 IMNMX VIMNMX UIMNMX PRMT UPRMT IABS POPC FLO BREV UFLO UPOPC UBREV "
    "FSETP FSEL FMNMX FADD FMUL FFMA HFMA2 HADD2 HMUL2 I2FP F2FP").split())

_GUARD_RE = re.compile(r"^\s*@!?(U?P)(\d)\b")


def heading(info: Dict[str, Any], line: int) -> str:
    """How a refusal names a block (its ``bracket`` options): as its author wrote its header, at its line."""
    tok = info.get("token") or TOKEN
    if info.get("text") is not None:
        return f'{tok}("{info["text"]}") at line {line}'
    return f"{tok}({info['store']}) at line {line}" if info.get("store") else f"{tok} at line {line}"


def called(info: Dict[str, Any], line: int) -> str:
    """How a note names a block: its text in quotes, else its :func:`heading`."""
    return f'"{info["text"]}"' if info.get("text") else heading(info, line)


def names(open_id: int) -> Tuple[str, str]:
    """The start sample's and the count's variables; the rewriter declares both before the open block."""
    return f"__pc{open_id}_start", f"__pc{open_id}_count"


#: one printf conversion the text may hold: flags, a width and a precision as digits (a ``*`` would take an
#: argument the header does not name), a length for an integer, and a conversion that prints a number or a
#: character. ``%s`` and ``%p`` would read through a name, and ``%n`` would write through one
_CONVERSION_RE = re.compile(r"%(?P<flags>[-+ #0]*)(?P<width>[0-9]*)(?:\.(?P<prec>[0-9]*))?"
                            r"(?P<len>hh|h|ll|l)?(?P<conv>[diouxXcfFeEgGaA%])")
#: the C type each conversion and length prints, as the casts that make a named value that type
_CASTS = {**{("d", n): c for n, c in (("", "(int)"), ("h", "(int)(short)"), ("hh", "(int)(signed char)"),
                                       ("l", "(long)"), ("ll", "(long long)"))},
          **{(conv, n): c for conv in "ouxX" for n, c in (
              ("", "(unsigned)"), ("h", "(unsigned)(unsigned short)"), ("hh", "(unsigned)(unsigned char)"),
              ("l", "(unsigned long)"), ("ll", "(unsigned long long)"))},
          ("c", ""): "(int)",
          **{(conv, n): "(double)" for conv in "fFeEgGaA" for n in ("", "l")}}
_CONVERSIONS_HELP = ("write %% for a percent sign, and give each conversion one of d i o u x X c f F e E g G a A, "
                     "with optional flags, a width and a precision in digits, and h, hh, l or ll on an integer")


def format_args(text: str, held: List[str]) -> List[str]:
    """The arguments that fill ``text``'s printf conversions: the header's names in order, each cast to its
    conversion's type, so ``"i=%d", i, v`` prints ``i`` as an int and holds ``v`` only. ValueError, naming
    the fault, for a conversion this text may not hold or one with no name left to fill it."""
    args: List[str] = []
    at = text.find("%")
    while at >= 0:
        m = _CONVERSION_RE.match(text, at)
        if m is None or (m["conv"] == "%" and m.group(0) != "%%"):
            raise ValueError(f"the text's '{text[at:at + 6]}' is not a conversion it may print; {_CONVERSIONS_HELP}")
        if m["conv"] != "%":
            cast = _CASTS.get(("d" if m["conv"] == "i" else m["conv"], m["len"] or ""))
            if cast is None:
                raise ValueError(f"the text's '{m.group(0)}' has a length its conversion does not take; "
                                 f"{_CONVERSIONS_HELP}")
            if len(args) == len(held):
                raise ValueError(f"the text's '{m.group(0)}' has no name left to print: each conversion prints "
                                 f"the next name after the text, and the header names {len(held)}; write %% "
                                 f"for a percent sign")
            args.append(f"{cast}({held[len(args)]})")
        at = text.find("%", m.end())
    return args


def open_rows(line: int, start: str, count: str) -> List[BodyRow]:
    # a stall of 12 or more must yield
    return [BodyRow(line=line, text=f"{{S{COUNT_STALL} Y}} MOV ${count}, RZ"),
            BodyRow(line=line, text="{S1} NOP"),
            BodyRow(line=line, text=f"{{S{OPEN_STALL} {_WAIT_ALL}}} CS2R.32 ${start}, SR_CLOCKLO")]


def close_rows(line: int, start: str, count: str, sub: int = OPEN_STALL) -> List[BodyRow]:
    """``sub``: D, the open capture's stall plus the stalls from the last body row to the close capture, the NOP's
    included (the driver's second pass sets it). The capture issues behind a NOP that waits as it does, so a body
    whose last row is a stall-1 row that waited on its operand reads, or an IMAD.HI or WIDE that holds the next row,
    has that time in its count: a clock read right after such a row reports the cycle without it
    (docs/research/FORUM_ISSUE_RESULTS.md). The
    close capture waits on every scoreboard, as the open one does, so the count holds the body's variable-latency
    work until its results are in: the author of a ``__clk__`` block cannot add that wait, unlike in a
    hand-written ``__sass__`` block."""
    # the start sample is read last, behind a free row: with an empty body the open capture's result is still
    # in flight here, and the scheduler can stretch that free row instead of the open capture's pinned stall
    return [BodyRow(line=line, text=_CLOSE_NOP),
            BodyRow(line=line, text=f"{{S{CLOSE_STALL} Y {_WAIT_ALL}}} CS2R.32 ${count}, SR_CLOCKLO"),
            BodyRow(line=line, text=f"IADD3 ${count}, ${count}, -{sub:#x}, RZ"),
            BodyRow(line=line, text=f"IADD3 ${count}, -${start}, ${count}, RZ")]


def _row_text(row: Any) -> str:
    return row["text"] if isinstance(row, dict) else row.text


def _blocks(m: Any) -> List[Any]:
    return m["blocks"] if isinstance(m, dict) else m.blocks


def _bracket(b: Any) -> Dict[str, Any]:
    return ((b.get("options") if isinstance(b, dict) else b.options) or {}).get("bracket") or {}


def _block_id(b: Any) -> int:
    return int(b["id"] if isinstance(b, dict) else b.id)


def _body(b: Any) -> List[Any]:
    return b["body"] if isinstance(b, dict) else b.body


def subtraction(close: Any) -> Optional[int]:
    """D in a close block's rows (a Block or its JSON), or None."""
    for row in _body(close):
        m = _SUB_RE.match(_row_text(row).strip())
        if m:
            return int(m.group("n"), 16)
    return None


def has_pairs(manifest: Any, manifests: Optional[List[Any]] = None) -> bool:
    """Whether any of the manifests (Manifest objects or their JSON) holds a ``__clk__``. A malformed
    one reads False, so the build's own check refuses it."""
    try:
        ms = ([manifest] if manifest is not None else []) + list(manifests or [])
        return any(_bracket(b).get("role") == "open" for m in ms for b in _blocks(m))
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def adjusted(manifest: Any, subs: Dict[int, int]) -> Any:
    """A copy of ``manifest`` (a Manifest or its JSON; None stays None) whose close blocks in ``subs`` subtract
    ``subs[id]`` (D). A close capture stored by an older tree, which waited on no scoreboard and issued right
    after the body's last row, or behind a NOP that waited on none, waits on every one and issues behind a NOP that
    waits as it does, as close_rows writes them now."""
    if manifest is None:
        return None
    import copy
    out = copy.deepcopy(manifest)
    for b in _blocks(out):
        for row in _body(b):
            if isinstance(row, dict):
                row.pop('required', None)
                row.pop('clock', None)
        if _bracket(b).get("role") != "close":
            continue
        for k, row in enumerate(_body(b)):
            text = _row_text(row)
            m = _SUB_RE.match(text.strip())
            if m and _block_id(b) in subs:
                text = f"IADD3 ${m.group('c')}, ${m.group('c')}, -{subs[_block_id(b)]:#x}, RZ"
            elif m or " SR_CLOCKLO" not in text or f" {_WAIT_ALL}}}" in text or not text.startswith("{"):
                continue
            else:
                text = text.replace("}", f" {_WAIT_ALL}}}", 1)
            if isinstance(row, dict):
                row["text"] = text
            else:
                _body(b)[k] = BodyRow(line=row.line, text=text)
        body = _body(b)
        for k, row in enumerate(body):
            if " SR_CLOCKLO" in _row_text(row):
                nop = (dict(row, text=_CLOSE_NOP) if isinstance(row, dict)
                       else BodyRow(line=row.line, text=_CLOSE_NOP))
                if isinstance(nop, dict):
                    nop.pop("clock", None)
                if k == 0 or base_opcode(_row_text(body[k - 1]).split("}", 1)[-1].strip()) != "NOP":
                    body.insert(k, nop)
                else:
                    # a NOP that waited on no scoreboard issued before a load's result, and D took a cycle
                    # the capture did not lose
                    body[k - 1] = nop
                break
    return out


def close_ids(*manifests: Any) -> Set[int]:
    """The close blocks of the manifests (Manifest objects or their JSON; None is skipped)."""
    return {_block_id(b) for m in manifests if m is not None for b in _blocks(m) if _bracket(b).get("role") == "close"}


def basis_notes(manifest: Manifest, subs: Dict[int, List[Tuple[Any, ...]]]) -> List[str]:
    """The build's warnings, at most one per block, for the copies whose D is not the one their close block
    subtracts: the copies of one block share its rows, so the close block subtracts the smallest D among them
    (driver._bracket_passes), and a copy whose D is larger counts that many cycles more than its own D would give.
    A copy whose D is smaller, which only a schedule the second pass changed can give, counts fewer and may wrap.
    ``subs``: prove's (function, copy, D, runs) per copy, where ``runs`` says the copy's own count runs to the
    close block's issue (its body branches), so the note measures it against that end (otherwise
    the note read 3 more than first-to-last issue where the copy read 7 more); a 3-tuple runs not."""
    notes = []
    for op, cl in pairs(manifest):
        have = subtraction(cl)
        got = [(c[0], c[1], c[2], bool(c[3]) if len(c) > 3 else False) for c in subs.get(cl.id, [])]
        if have is None or all(want == have for _fn, _k, want, _r in got):
            continue
        fns = sorted({fn for fn, _k, _d, _r in got})
        per_fn = {fn: sum(1 for f, _k, _d, _r in got if f == fn) for fn in fns}

        def who(fn: str, k: int) -> str:
            if len(fns) > 1:
                return f"function {fn}" + (f" copy {k}" if per_fn[fn] > 1 else "")
            return f"copy {k}" if per_fn[fn] > 1 else "it"
        parts = []
        for runs, end in ((False, "the first row's issue to the last's"),
                          (True, "the first row's issue to the close block's issue")):
            for word, off in (("more", [(who(fn, k), want - have) for fn, k, want, r in got
                                        if r == runs and want > have]),
                              ("fewer", [(who(fn, k), have - want) for fn, k, want, r in got
                                         if r == runs and want < have])):
                if off:
                    names_ = [w for w, _d in off]
                    ds = {d for _w, d in off}
                    many = len(names_) > 1
                    parts.append(f"{', '.join(names_[:-1]) + ' and ' if many else ''}{names_[-1]} "
                                 f"{'count' if many else 'counts'} {'up to ' if len(ds) > 1 else ''}{max(ds)} "
                                 f"cycle(s) {word} than {end}")
        shared = len(got) > 1 and have == min(want for _fn, _k, want, _r in got)
        notes.append(("" if len(fns) > 1 else f"function {fns[0]}: ")
                     + f"{heading(op.options['bracket'], op.line)}: its close block "
                     f"subtracts {have}" + (", the smallest D of the copies that share it" if shared else "")
                     + (", since the first pass could not read D from the schedule" if have == 0 else "")
                     + ", so " + ", and ".join(parts)
                     + ("" if all(want >= have for _fn, _k, want, _r in got)
                        else ", and one that would fall below 0 reads 0"))
    return notes


def pairs(manifest: Manifest) -> List[Tuple[Any, Any]]:
    """(open block, close block) of every ``__clk__`` in ``manifest``."""
    by_id = {b.id: b for b in manifest.blocks}
    out = []
    for b in manifest.blocks:
        br = (b.options or {}).get("bracket")
        if br and br.get("role") == "open":
            out.append((b, by_id[int(br["pair"])]))
    return out


def in_loop(manifest: Manifest, err: InlineSassError) -> Optional[InlineSassError]:
    """A ``multi_entry_region`` match refusal ``err`` again, led by the ``__clk__`` blocks and the loops they sit
    in, or None, which keeps the matcher's words. It leads only a build whose blocks are all ``__clk__`` blocks in
    loops the source scan sees. Every ``multi_entry_region`` (region.py, jumptables.py) is about a block's marker
    loop, and one of its causes is a branch into that loop that the patch cannot keep as the block's entry (§9).
    Its causes come with their own fix, which may keep the block in the loop, or with none, so the matcher's
    words, fix and hint stay as they are and only the loop is added. Nothing here proves that the build kept the
    loop."""
    opened = [(b.options["bracket"], b.line) for b, _cl in pairs(manifest)]
    held = [(br, line) for br, line in opened if br.get("loop") is not None]
    # only a refusal about a block's marker loop: otherwise a functions= typo took the loop's advice,
    # and a marker_base_not_uniform row may be the kernel's own access, even in a kernel with no
    # block, so that refusal keeps the matcher's words, which say both and give the
    # loop's fix (holds the unrolling advice it had)
    if err.code != "multi_entry_region":
        return None
    # in_loop does not work out which block the refusal is about, so a build with a block outside a loop the scan
    # sees keeps the matcher's words: a block of another kind (a kept __sass__ loop's
    # refusal named an unrolled __clk__), or a __clk__ outside a loop or in one the scan cannot see, such as a
    # caller's (the refusal was led by the other block alone)
    if not held or len(held) < len(opened) or any(not (b.options or {}).get("bracket") for b in manifest.blocks):
        return None
    named = " and ".join(f"{heading(br, line)} (in the loop at line {br['loop']})" for br, line in held)
    # with several, any of them may be the one, so it names them all as candidates (naming one alone,
    # an unrolled block that built was told to unroll)
    lead = named if len(held) == 1 else f"one of {named}"
    # the matcher's words name their own cause, with that cause's fix or none, so they
    # are quoted as they are
    return InlineSassError(err.code, f"{lead}: the match refused the block in its loop. The matcher said: "
                           f"{err.message}", line=err.line, col=err.col, detail=err.detail, hint=err.hint)


def _marked_name(label: str) -> str:
    """The file name the line table names (rewrite.RewriteResult.marked_filename)."""
    base = os.path.basename(label.replace("\\", "/"))
    return "marked.cu" if not base or base == "<src>" or "<" in base or ">" in base else base


def _positions(insn: Any) -> Tuple[Tuple[Optional[str], Optional[int]], ...]:
    """Every source position a row comes from: its own line, then each call site it was inlined at."""
    return ((insn.file, insn.line),) + tuple((f, ln) for f, ln in (insn.chain or ()) if (f, ln) != (insn.file, insn.line))


def _images(xl: Optional[Dict[int, Tuple[int, ...]]], line: int) -> Set[int]:
    """The compiled lines a marked line maps to (contract §13.1); None is identity."""
    if xl is None:
        return {int(line)}
    got = xl.get(int(line)) or ()
    return {int(got)} if isinstance(got, int) else {int(g) for g in got}


def _marked(xl: Optional[Dict[int, Tuple[int, ...]]]) -> Callable[[Optional[int]], Optional[int]]:
    """The inverse of :func:`_images`: a compiled line -> the marked line it comes from, which is the author's
    line, for a note; a line the map does not name stays as it is."""
    if xl is None:
        return lambda ln: ln
    back = {c: int(m) for m in xl for c in _images(xl, m)}
    return lambda ln: back.get(ln, ln) if ln is not None else None


def prove(cubin: bytes, manifest: Manifest, *, workdir: str,
          held: Optional[Dict[int, Set[str]]] = None,
          translation: Optional[Dict[int, Optional[Dict[int, Tuple[int, ...]]]]] = None,
          rw: Optional[Callable[[str], Optional[Tuple[Set[str], Set[str]]]]] = None
          ) -> Tuple[List[str], Dict[int, List[Tuple[str, int, int, bool]]]]:
    """Refuse (``bracket_crossed``) unless, in every function, each ``__clk__`` body's rows lie
    between its two captures, or run between them in time (_away); one pair of captures per copy ptxas made of the
    body. A row between them that is not the body's is counted, and named in one note (counted_note).
    ``held``: block id -> the functions the match placed it in. Only those functions are read, and each must
    show its captures, so a line table the proof cannot place refuses rather than passing. ``translation``:
    block id -> marked line -> compiled lines (driver._block_translation), None for identity. The notes describe
    the count with the D each close block in ``manifest`` subtracts, so they hold for the build as it prints.
    -> (notes for the build's warnings, close block id -> (function, copy, D, whether the copy's count runs to
    the close block's issue) per copy in the order found).
    D is the open capture's stall plus the stalls from the body's last row to the close capture, the close
    block's NOP's included (just the open capture's and the NOP's for an empty body): the close capture issues
    that many cycles after the body's last row's issue less the start sample."""
    todo = pairs(manifest)
    if not todo:
        return [], {}
    from rsi_core import ctrl
    from .. import nvtools
    path = os.path.join(workdir, "brackets.cubin")
    with open(path, "wb") as fh:
        fh.write(cubin)
    try:
        listing = nvtools.disasm(path, inline_info=True, encodings=True, include_labels=True)
    except Exception as e:      # nvtools.DisasmError, a timeout or a crash: no line table, no proof
        raise InlineSassError(
            "bracket_crossed",
            f"{TOKEN}: nvdisasm -gi could not list the patched cubin ({str(e)[:300]}), so the proof "
            "cannot show that the body stays between the captures, and the build stops. The fix: retry, or "
            "time the code with a __sass__ block's cycles(t) instead") from e
    finally:
        os.remove(path)
    notes: List[str] = []
    subs: Dict[int, List[Tuple[str, int, int, bool]]] = {}
    # one block can sit in several functions (a helper inlined into two kernels): its notes merge across them,
    # so it gets one of each kind
    accs: Dict[int, Dict[str, Any]] = {}
    for fn, recs in nvtools.by_function(listing).items():
        insns, labels, pending = [], {}, []
        for r in recs:
            if r.label:
                pending.append(r.label)
            elif r.idx >= 0:
                labels.update((lab, len(insns)) for lab in pending)
                pending = []
                insns.append(r)
        labels.update((lab, len(insns)) for lab in pending)
        rows = [(r.sass, _positions(r)) for r in insns]
        stalls = [None if r.ic is None else ctrl.get(int(r.ic), "stall") for r in insns]
        waits = [None if r.ic is None else ctrl.get(int(r.ic), "wait") for r in insns]
        # the scoreboards each row sets (7 = none): the close capture's wait costs time only on one a body row set
        sets = [() if r.ic is None else tuple(b for b in (ctrl.get(int(r.ic), "wbar"), ctrl.get(int(r.ic), "rbar"))
                                              if b != 7) for r in insns]
        for op, cl in todo:
            expect = None
            if held is not None:
                expect = fn in held.get(op.id, ()) or fn in held.get(cl.id, ())
                if not expect:
                    continue
            xl_op = (translation or {}).get(op.id)
            first, last = op.options["bracket"]["body"]
            lines = (_images(xl_op, op.line), _images((translation or {}).get(cl.id), cl.line),
                     set().union(*(_images(xl_op, ln) for ln in range(first, last + 1))))
            acc = accs.setdefault(op.id, _new_acc())
            _got, ds = _prove_one(fn, rows, _marked_name(op.options["bracket"]["file"]), op, cl, stalls,
                                  lines=lines, expect=bool(expect), waits=waits, sets=sets, rw=rw, labels=labels,
                                  marked=_marked(xl_op), shared=subtraction(cl), acc=acc)
            subs.setdefault(cl.id, []).extend((u["fn"], u["k"], u["d"], u["runs"]) for u in acc["units"]
                                              if u["fn"] == fn)
    for op, _cl in todo:
        if op.id in accs:
            notes += _render(op, accs[op.id])
    return notes, subs


def _new_acc() -> Dict[str, Any]:
    """What _prove_one gathers for one block's notes: one unit per copy in each function that holds it."""
    return {"units": []}


def _and(words: List[str]) -> str:
    return ", ".join(words[:-1]) + " and " + words[-1] if len(words) > 1 else "".join(words)


def _render(op: Any, acc: Dict[str, Any]) -> List[str]:
    """One block's notes from what _prove_one gathered per copy. Each kind of note is said once for every copy it
    holds for, and names those copies when it does not hold for all of them, so each note is true of every copy it
    covers (a merged note claimed for every function what held for one)."""
    info = op.options["bracket"]
    text = called(info, op.line)
    units = acc["units"]
    everyone = [(u["fn"], u["k"]) for u in units]
    fns = sorted({f for f, _k in everyone})

    def where(group: List[Tuple[str, int]]) -> str:
        if len(group) == len(everyone):
            return ""
        parts = []
        for f in fns:
            ks = [str(k) for g, k in group if g == f]
            if ks:
                cop = "" if len(ks) == sum(1 for g, _k in everyone if g == f) else \
                    ("copy " if len(ks) == 1 else "copies ") + _and(ks)
                parts.append(" ".join(x for x in (f"function {f}" if len(fns) > 1 else "", cop) if x))
        return " in " + _and(parts)

    def groups(key: Callable[[Dict[str, Any]], Any]) -> List[Tuple[Any, List[Tuple[str, int]]]]:
        out: Dict[Any, List[Tuple[str, int]]] = {}
        for u in units:
            if key(u):
                out.setdefault(key(u), []).append((u["fn"], u["k"]))
        return list(out.items())

    def at(ln: Optional[int]) -> str:
        return f" at line {ln}" if ln is not None else ""
    notes = []
    for (root, ln, runs), g in groups(lambda u: u["leave"]):
        notes.append(f"{text}{where(g)} also counts ptxas's out-of-line code when a warp takes the {root}{at(ln)}"
                     + (", which only a warp that is not converged does" if root == "BRA.DIV" else "")
                     + (", and runs to the close block's issue, with the stall of the last row a lane issues"
                        if runs else ""))
    for (root, ln, cycles, rows), g in groups(lambda u: u["early"]):
        notes.append(f"{text}{where(g)} also counts up to {cycles} cycle(s) before the body's first row, which a "
                     f"lane issues after the {root}{at(ln)}" + (f" ({_and(_name_rows(rows))})" if rows else ""))
    for what, g in groups(lambda u: u["branches"]):
        # the row before the close block's NOP need not be the last one a lane issued
        notes.append(f"{heading(info, op.line)}{where(g)}: {what}, so its count runs to the "
                     "close block's issue and includes the stall of the last row a lane issues")
    for counted, g in groups(lambda u: tuple(sorted(u["counted"].items(), key=lambda kv: (kv[0][1] or 0, kv[0][0])))):
        notes.append(counted_note(text, dict(counted), where(g)))
    return notes


def _name_rows(keys: Tuple[Tuple[str, Optional[int]], ...]) -> List[str]:
    """"IADD3 at line 9" per (opcode, line), "2 IADD3 rows at line 9" for two of one."""
    out = []
    for key in dict.fromkeys(keys):
        n = keys.count(key)
        out.append((f"{n} {key[0]} rows" if n > 1 else key[0]) + (f" at line {key[1]}" if key[1] is not None else ""))
    return out


Position = Tuple[Optional[str], Optional[int]]


def _prove_one(fn: str, rows: List[Tuple[str, Tuple[Position, ...]]], name: str, op: Any, cl: Any,
               stalls: Optional[List[Optional[int]]] = None, *,
               lines: Optional[Tuple[Set[int], Set[int], Set[int]]] = None, expect: bool = False,
               waits: Optional[List[Optional[int]]] = None,
               sets: Optional[List[Tuple[int, ...]]] = None,
               rw: Optional[Callable[[str], Optional[Tuple[Set[str], Set[str]]]]] = None,
               labels: Optional[Dict[str, int]] = None,
               marked: Optional[Callable[[Optional[int]], Optional[int]]] = None, shared: Optional[int] = None,
               acc: Optional[Dict[str, Any]] = None) -> Tuple[List[str], List[int]]:
    """``rows``: (text, positions) per row of ``fn``; ``lines``: the compiled lines of the header, the close
    and the body (the manifest's own when None); ``expect``: the match placed a block of the pair in ``fn``;
    ``rw(text)``: (registers read, registers written), or None when the register model cannot name them, for
    the cycles a row that is not the body's adds (None: each adds its stall); ``labels``: each branch label of
    ``fn`` -> the row it names (None: no branch is followed); ``marked``: a compiled line -> the author's, for the
    notes (_marked); ``shared``: the D the close block subtracts (prove passes the one in its manifest), so the
    notes name what a copy whose own D is larger keeps; ``acc``: gathers the notes for prove to merge across
    functions (_new_acc), and then none are returned. -> (notes, each copy's D)."""
    first, last = op.options["bracket"]["body"]
    open_at, close_at, body = lines or ({op.line}, {cl.line}, set(range(first, last + 1)))

    def on(positions: Tuple[Position, ...], want: Set[int]) -> bool:
        return any(ln in want and os.path.basename(f or "") == name for f, ln in positions)

    starts = [i for i, (t, at) in enumerate(rows) if _CAPTURE_RE.match(t) and on(at, open_at)]
    ends = [i for i, (t, at) in enumerate(rows) if _CAPTURE_RE.match(t) and on(at, close_at)]
    info = op.options["bracket"]
    text = called(info, op.line)

    def refuse(why: str, fix: str = "make the body's work feed a value the code after the block reads, or "
               "move the code the row comes from out of the body",
               then: str = "The count would not time the body alone", **detail: Any) -> InlineSassError:
        return InlineSassError(
            "bracket_crossed",
            f"function {fn}: {heading(info, op.line)}: {why}. {then}, so the build stops. "
            f"The fix: {fix}",
            line=op.line, detail={"function": fn, "open_line": op.line, "close_line": cl.line, **detail})

    if not starts and not ends:
        if expect:
            raise refuse(f"the build placed its blocks in this function, but no clock capture there carries "
                         f"{name} line {sorted(open_at)} or {sorted(close_at)} in the line table, so the proof "
                         "cannot find the body", open_lines=sorted(open_at), close_lines=sorted(close_at))
        return [], []
    if len(starts) != len(ends) or any(s >= e for s, e in zip(starts, ends)) \
            or any(e >= s for e, s in zip(ends, starts[1:])):
        raise refuse(f"the start captures (rows {starts}) and end captures (rows {ends}) do not pair up in "
                     "order", starts=starts, ends=ends)
    inside: Set[int] = set()
    # a row between the captures that is not the body's stays, and the count says so:
    # the patch moved out or deleted every one it could (hoist_plan, the dead-producer sweep)
    foreign: Set[int] = set()
    for s, e in zip(starts, ends):
        for i in range(s + 1, e):
            if on(rows[i][1], body):
                inside.add(i)
            elif base_opcode(rows[i][0]) != "NOP":
                # a NOP does no work: its slot is spacing, ptxas's or a dead row's the patch kept (the deadness proof)
                foreign.add(i)
    # rows outside the captures that run between them in time, as ptxas's path for a warp that is not converged
    # at a shuffle (BRA.DIV) does: the body's own work, which the count holds when a warp takes it
    away: Dict[int, Optional[Set[int]]] = {}
    backs: Dict[int, Set[int]] = {}
    loops: Set[int] = set()
    # the close block's NOP (close_rows) is the capture's own, so each window ends before it: a path that comes back
    # to it, or a branch onto it, is one onto the capture, and the row before it is the last one a lane issued
    #
    wends = {s: e - 1 if e - 1 > s and base_opcode(rows[e - 1][0]) == "NOP" and on(rows[e - 1][1], close_at)
             else e for s, e in zip(starts, ends)}
    for s in starts:
        away[s] = _away(rows, labels, s, wends[s], back=backs.setdefault(s, set()), loops=loops)
    out_of_line = set().union(*(a for a in away.values() if a))
    # a body row on such a path still runs between the captures (a body wholly out of line)
    away_body = {s: {i for i in (a or ()) if on(rows[i][1], body)} for s, a in away.items()}
    for i, (t, at) in enumerate(rows):
        # the function's end, a branch to itself, and the NOPs that pad it never run, whatever line they carry
        if base_opcode(t) == "NOP" or (_UNCOND_RE.match(t) and _targets(t, labels) == {i}):
            continue
        if i not in inside and i not in out_of_line and on(at, body):
            ln = next(ln for f, ln in at if ln in body and os.path.basename(f or "") == name)
            if i in loops:
                # its own reason: the path is ptxas's and the body is fine
                raise refuse(f"row {i} '{t}' from body line {ln} lies on ptxas's out-of-line path, which can reach "
                             "its own rows again, so the proof cannot show that a lane comes back to the close "
                             "capture", fix="time the code with a __sass__ block's cycles(t) instead",
                             then="The count might never end", row=i, text=t, at=[at[0][0], ln])
            raise refuse(f"row {i} '{t}' comes from body line {ln} but lies outside the captures", row=i,
                         text=t, at=[at[0][0], ln])
    # read after the rows outside, which name the cause more exactly: ptxas merged the body's work with code
    # before the block, or folded it to a constant, so the count would time nothing (for example
    # `y = a * b + a` with an earlier `a * b + a`)
    if op.options["bracket"].get("code") and any(not inside.intersection(range(s + 1, e)) and not away_body[s]
                                                 for s, e in zip(starts, ends)):
        raise refuse("no row of the body lies between the captures although the body has code: ptxas computed it "
                     "elsewhere (merged with code before the block, or folded to a constant)",
                     fix="name in the header every value the body reads or writes, and time work whose inputs "
                     "are not known at compile time", starts=starts, ends=ends)
    ds: List[int] = []
    mine_acc = acc if acc is not None else _new_acc()

    def stall(i: int) -> int:
        st = (stalls or [None] * len(rows))[i]
        return 0 if st is None else st

    def waited(i: int, e: int) -> bool:
        """Whether a row after ``i``, up to the close capture ``e``, waits on a scoreboard row ``i`` sets."""
        mine = (sets or [()] * len(rows))[i]
        return bool(mine) and any((waits or [None] * len(rows))[m] and any(((waits or [])[m] >> b) & 1 for b in mine)
                                  for m in range(i + 1, e + 1))

    def key_of(i: int) -> Tuple[str, Optional[int]]:
        # the first position in the author's file, as the out-of-line note takes it: a row inlined from a CUDA
        # header carries the header's line first (the first position alone read "SHFL at line 448")
        f, ln = next(((f, ln) for f, ln in rows[i][1] if os.path.basename(f or "") == name), rows[i][1][0])
        # the full opcode, as the out-of-line note names a row (not "BRA" beside "BRA.DIV")
        return _opcode(rows[i][0]), marked(ln) if marked and os.path.basename(f or "") == name else ln

    def cost(i: int, e: int, whole: bool = False) -> Optional[int]:
        """About how many cycles row ``i`` adds to the count that ends at the close capture ``e``: a variable
        time when a later row or the close capture waits on a scoreboard it sets, its stall when a later row
        reads what it writes (or the register model cannot say), and else its issue slot, 1 cycle, since the
        stall after it is the wait the next row had anyway. ``whole``: no body row lies between the captures, so
        no body row's wait covers its stall."""
        if waited(i, e):
            return None
        if whole:
            return stall(i)
        got = rw(rows[i][0]) if rw is not None else None
        if got is None:
            return stall(i)
        for m in range(i + 1, e):
            later = rw(rows[m][0])
            if later is None or got[1] & (set(later[0]) | _guard(rows[m][0])):
                return stall(i)
        return 1

    for k, (s, e_cap) in enumerate(zip(starts, ends)):
        st = (stalls or [None] * len(rows))[s]
        d = OPEN_STALL if st is None else st
        # D takes out the close block's NOP's cycle on every path, so a count reads as it did before the capture had
        # one (a body that branched read the NOP's cycle). waited() still reads
        # the waits up to the NOP, which waits as the capture does
        e = wends[s]
        d += sum(stall(i) for i in range(e, e_cap))
        bodies = sorted(inside.intersection(range(s + 1, e)))
        others = sorted(foreign.intersection(range(s + 1, e)))
        window = set(range(s + 1, e))
        # a row that names a label, such as a WARPSYNC.COLLECTIVE, is a transfer too, since a lane may take it past
        # the rows after it, whether the label leaves the window (StopIteration) or not
        # (one to the body's first row skipped a NOP's 15 cycles that D took out)
        transfers = [i for i in range(s + 1, e) if _TRANSFER_RE.match(rows[i][0])
                     or _targets(rows[i][0], labels) != set()]
        # a branch whose stall D took out is named by the out-of-line, early or branch note, not again as a row
        # from outside the block (not "BRA at line 3" beside "the BRA.DIV at line 3")
        branches = set(transfers)
        # a row before the body's first row only delays it, a NOP as much as any, so the count starts at the
        # body's first row (a NOP there read its stall more); a lane that takes a branch can skip
        # the rows after it, so no row past the first branch is left out
        lead = min(bodies[0] if bodies else e, transfers[0] + 1 if transfers else e)
        d += sum(stall(i) for i in range(s + 1, lead))
        unit: Dict[str, Any] = {"fn": fn, "k": k, "leave": None, "early": None, "branches": None, "counted": {}}
        mine: Dict[Tuple[str, Optional[int]], Tuple[int, Optional[int]]] = unit["counted"]
        if bodies and lead < bodies[0]:
            # so a lane that passes the rows between that branch and the body's first row counts them, NOPs too:
            # one note gives their cycles and names the foreign rows among them (otherwise
            # a NOP's 15 cycles there went unsaid, and the note blamed a straight body)
            early = tuple(key_of(i) for i in others if lead <= i < bodies[0] and not waited(i, e))
            cycles = sum(stall(i) for i in range(lead, bodies[0]))
            if cycles:
                unit["early"] = key_of(lead - 1) + (cycles, early)
            # a branch there that jumps no further than the body's first row leaves every lane on the body from
            # that row on, so it does not move the count's end
            if all(t >= bodies[0] or (_targets(rows[t][0], labels) or {e}) <= set(range(t + 1, bodies[0] + 1))
                   for t in transfers):
                transfers = [t for t in transfers if t >= bodies[0]]
        held = [i for i in others if i >= (bodies[0] if bodies else lead)]
        trips = away.get(s)
        if trips:
            first = next((i for i in transfers if (_targets(rows[i][0], labels) or set()) - window), None)
            # a branch out to such a path and back leaves the count's end where it is: the row before the close
            # block's NOP is the last one a lane issued, as long as nothing jumps onto that NOP, and every path
            # comes back at or before the body's last row, so a lane that takes it issues that row too
            linear = bool(bodies) and bool(backs.get(s)) and max(backs[s]) <= bodies[-1] \
                and e - 1 not in transfers and not _jumped_to(rows, labels, e) \
                and all(_targets(rows[i][0], labels) and _targets(rows[i][0], labels) <= trips for i in transfers)
            if first is not None:
                unit["leave"] = key_of(first) + (not linear,)
                held = [i for i in held if i != first]
            if linear:
                transfers = []
        if transfers:
            if bodies and not trips:
                unit["branches"] = "the body branches" if transfers[-1] >= bodies[0] else "a row before the body branches"
        elif bodies:
            # the count ends at the body's last row: its stall, and every row after it, are left out
            d += sum(stall(i) for i in range(bodies[-1], e))
            held = [i for i in held if i < bodies[-1]]
        # each copy's rows, by opcode and line, with the cycles they add together (two rows of one
        # line read as one)
        for i in held:
            n, c = mine.get(key_of(i), (0, 0))
            ci = cost(i, e, whole=not bodies)
            mine[key_of(i)] = (n + 1, None if c is None or ci is None else c + ci)
        # a copy whose D is larger than the one the close block subtracts keeps part of what its D took out, the
        # stalls of the rows before the body's first row and after its last, so a foreign row among them is in
        # its count too, at up to that excess. A branch there is named by its own note
        excess = d - shared if shared is not None and d > shared else 0
        for i in others:
            if excess <= 0:
                break
            if i in held or i in branches or waited(i, e) or (bodies and lead <= i < bodies[0]):
                continue
            ci = min(stall(i), excess)
            excess -= ci
            n, c = mine.get(key_of(i), (0, 0))
            mine[key_of(i)] = (n + 1, None if c is None else c + ci)
        # a row before the body's first or after its last adds no issue to the count, but one that sets a
        # scoreboard the close capture waits on holds the count until its result is in
        for i in others:
            if i not in held and waited(i, e):
                mine[key_of(i)] = (mine.get(key_of(i), (0, 0))[0] + 1, None)
        # the close block's NOP and capture wait on every scoreboard (close_rows), so the count runs on until the
        # body's last variable-latency result is in, less the last row's stall, whenever that is later than its last
        # issue
        ds.append(d)
        unit.update(d=d, runs=bool(transfers))
        mine_acc["units"].append(unit)
    if acc is not None:
        return [], ds
    return _render(op, mine_acc), ds


# a jump with no guard and no condition, after which nothing falls through. It assumes nvdisasm prints such a
# jump bare or with .U alone (sasstrace/slots.py reads it so too): any other modifier, such as .DIV or .CONV, may
# fall through, and a condition operand sits between the opcode and the label
_UNCOND_RE = re.compile(r"^(?:BRA|JMP)(?:\.U)?\s+`")
# a row after which a path leaves the code the proof follows
_LEAVE_RE = re.compile(r"^(?:@!?U?P(?:T|\d+)\s+)?(?:EXIT|RET|CALL|BRX|BRXU|JMX|JMXU|KILL|BPT)\b")
# the most rows _away follows before it gives up
_AWAY_MAX = 4096


def _opcode(text: str) -> str:
    """The opcode with its modifiers, after any guard: "BRA.DIV" for '@P0 BRA.DIV UR4, `(.L_x_1)'."""
    return re.sub(r"^@!?U?P(?:T|\d+)\s+", "", text).split(None, 1)[0] if text.strip() else ""


def _targets(text: str, labels: Optional[Dict[str, int]]) -> Optional[Set[int]]:
    """The rows the labels in ``text`` name, or None when a local label (``.L_``, or ptxas's ``$__internal_``
    subroutines') is not in ``labels``. Another symbol, such as ``CALL.ABS.NOINC `(vprintf)``` or the function's
    own name in a RET, names no row of the function and adds none, as regflow_edge.rows_from_insns
    reads it."""
    got = set()
    for lab in _LABEL_REF_RE.findall(text):
        if lab in (labels or {}):
            got.add(labels[lab])
        elif lab.startswith((".L_", "$__internal_")):
            return None
    return got


def _jumped_to(rows: List[Tuple[str, Tuple[Position, ...]]], labels: Optional[Dict[str, int]], e: int) -> bool:
    """Whether a branch anywhere in the function names row ``e``."""
    at_e = {lab for lab, k in (labels or {}).items() if k == e}
    return bool(at_e) and any(lab in at_e for t, _at in rows for lab in _LABEL_REF_RE.findall(t))


def _away(rows: List[Tuple[str, Tuple[Position, ...]]], labels: Optional[Dict[str, int]], s: int, e: int,
          back: Optional[Set[int]] = None, loops: Optional[Set[int]] = None) -> Optional[Set[int]]:
    """The rows outside the captures ``s`` and ``e`` that a branch between them jumps to, such as ptxas's
    out-of-line path for a warp that is not converged at a shuffle (BRA.DIV), when every path from there comes
    back between the captures, so those rows run between them in time. Empty when no branch leaves; None when a
    path does not come back (it ends, calls, jumps onto the close capture or to a label the listing does not
    name) or ``labels`` is None. ``back`` collects the rows between the captures where the paths come back, and
    ``loops`` the rows of a path refused because it can reach its own rows again."""
    if labels is None:
        return None
    todo: List[int] = []
    for i in range(s + 1, e):
        got = _targets(rows[i][0], labels)
        if got is None:
            return None
        todo += [k for k in got if not s < k < e]
    seen: Set[int] = set()
    nexts: Dict[int, Set[int]] = {}
    while todo:
        k = todo.pop()
        if s < k < e or k in seen:
            continue
        if k == e or k >= len(rows) or len(seen) >= _AWAY_MAX:
            return None
        t = rows[k][0]
        if _LEAVE_RE.match(t) or _CAPTURE_RE.match(t):
            return None
        seen.add(k)
        got = _targets(t, labels)
        if got is None:
            return None
        nexts[k] = got | (set() if _UNCOND_RE.match(t) else {k + 1})
        todo += sorted(nexts[k])
    # every row on the path must lead back between the captures, or a lane that reaches it loops there for
    # good (two rows that branch to each other)
    homes = {m for nx in nexts.values() for m in nx if s < m < e}
    froms: Dict[int, Set[int]] = {}
    for k, nx in nexts.items():
        for m in nx:
            froms.setdefault(m, set()).add(k)
    found = set().union(*(froms[m] for m in homes)) if homes else set()
    todo = sorted(found)
    while todo:
        for p in froms.get(todo.pop(), ()):
            if p not in found:
                found.add(p)
                todo.append(p)
    if found != seen:
        return None
    # and no row may lead back to itself: a branch whose predicate the path leaves unchanged keeps a lane looping
    # there for good, although the cycle has a way out. ptxas's divergence paths run
    # straight through and back
    state: Dict[int, int] = {}
    for root in sorted(seen):
        if root in state:
            continue
        state[root] = 1
        stack = [(root, iter(sorted(m for m in nexts[root] if m in seen)))]
        while stack:
            k, it = stack[-1]
            m = next(it, None)
            if m is None:
                state[k] = 2
                stack.pop()
            elif state.get(m) == 1:
                if loops is not None:
                    loops.update(seen)
                return None
            elif m not in state:
                state[m] = 1
                stack.append((m, iter(sorted(x for x in nexts[m] if x in seen))))
    if back is not None:
        back.update(homes)
    return seen


def counted_note(name: str, counted: Dict[Tuple[str, Optional[int]], Tuple[int, Optional[int]]],
                 where: str = "") -> str:
    """The one quiet note for the rows that are not the body's and stay in a count: each opcode and line, with
    how many rows it is and about how many cycles they add (None: a variable time, since one waits for a
    result)."""
    items = []
    for (root, ln), (rows, cycles) in sorted(counted.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0])):
        at = (f"{rows} {root} rows" if rows > 1 else root) + (f" at line {ln}" if ln is not None else "")
        items.append(f"{at}, a variable time" if cycles is None else
                     f"{at}, about {cycles} cycle{'' if cycles == 1 else 's'}")
    n = sum(rows for rows, _c in counted.values())
    return f"{name}{where} also counts {n} row{'' if n == 1 else 's'} from outside the block ({'; '.join(items)})"


def _on(positions: Tuple[Position, ...], want: Set[int], name: str) -> bool:
    return any(ln in want and os.path.basename(f or "") == name for f, ln in positions)


@dataclass
class Window:
    """One copy of a ``__clk__`` in one function of ptxas's cubin, before the patch: the rows strictly
    between the open block's marker loop (its last row ``lo``) and the close block's (its first row ``hi``),
    which of them are the body's, and each row's own source position (a row the line table does not place has
    none)."""
    function: str
    open_key: Tuple[str, int, int]
    lo: int
    hi: int
    body: Set[int]
    at: Dict[int, Position]
    name: str
    text: str
    open_line: int
    close_line: int
    first: int
    last: int
    open_region: Tuple[int, int] = (0, 0)


def windows(cubin: bytes, manifest: Manifest, match: Any, *, workdir: str,
            translation: Optional[Dict[int, Optional[Dict[int, Tuple[int, ...]]]]] = None) -> List[Window]:
    """Every pair's window in each function the match placed it in, read from ``cubin`` (ptxas's, with the
    marker loops) as ``prove`` reads the patched one. A function whose loops do not pair up in order, or a
    cubin nvdisasm cannot list, gives no window: nothing moves there, and ``prove`` names the fault."""
    todo = pairs(manifest)
    if not todo or not getattr(match, "instances", None):
        return []
    from .. import nvtools
    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, "brackets_base.cubin")
    with open(path, "wb") as fh:
        fh.write(bytes(cubin))
    try:
        listing = nvtools.disasm(path, inline_info=True, encodings=True)
    except Exception:       # nvtools.DisasmError, a timeout or a crash
        return []
    finally:
        os.remove(path)
    by_addr = {fn: {r.addr: r for r in insns if r.idx >= 0} for fn, insns in nvtools.by_function(listing).items()}
    out: List[Window] = []
    for op, cl in todo:
        br = op.options["bracket"]
        first, last = br["body"]
        xl = (translation or {}).get(op.id)
        body_lines = set().union(*(_images(xl, ln) for ln in range(first, last + 1)))
        name = _marked_name(br["file"])
        for fn in sorted({i.function for i in match.instances if i.block_id in (op.id, cl.id)}):
            rows = (match.functions or {}).get(fn)
            opens = sorted((i for i in match.instances if i.function == fn and i.block_id == op.id),
                           key=lambda i: i.region[0])
            closes = sorted((i for i in match.instances if i.function == fn and i.block_id == cl.id),
                            key=lambda i: i.region[0])
            regions = [r for o, c in zip(opens, closes) for r in (o.region, c.region)]
            if rows is None or len(opens) != len(closes) or any(a[1] >= b[0] for a, b in zip(regions, regions[1:])):
                continue
            listing_fn = by_addr.get(fn, {})
            for o, c in zip(opens, closes):
                body: Set[int] = set()
                at: Dict[int, Position] = {}
                for i in range(o.region[1] + 1, c.region[0]):
                    insn = listing_fn.get(rows.addrs[i])
                    if insn is None:
                        continue
                    pos = _positions(insn)
                    at[i] = pos[0]
                    if _on(pos, body_lines, name):
                        body.add(i)
                out.append(Window(function=fn, open_key=(fn, o.block_id, o.index), lo=o.region[1], hi=c.region[0],
                                  body=body, at=at, name=name, text=called(br, op.line), open_line=op.line,
                                  close_line=cl.line, first=first, last=last, open_region=tuple(o.region)))
    return out


def hoist_notes(hoisted: List[Dict[str, Any]],
                translation: Optional[Dict[int, Optional[Dict[int, Tuple[int, ...]]]]] = None) -> List[str]:
    """The build's warnings for the rows the patch moved out of a window (PatchResult.hoisted), at most one short
    note per block: only rows that leave the count other than exact, because the
    body reads what they compute, which the count then leaves out, or because their slot's cycles stay on a body
    row. A row whose slot's cycles the start capture's or the last row's stall take, which the count subtracts,
    says nothing. ``translation``: as for :func:`prove`, so a note names the author's line.
    """
    by: Dict[str, Dict[str, Dict[str, None]]] = {}
    for h in hoisted:
        lands = h.get("lands")
        kind = "read" if h.get("read_by") else "slot" if lands not in (None, "start", "last") else None
        if kind is None:
            continue
        _f, ln = h["at"]
        ln = _marked((translation or {}).get(h.get("block")))(ln)
        by.setdefault(h["text"], {"read": {}, "slot": {}})[kind][f"{_opcode(h['sass'])} at line {ln}"] = None
    out = []
    for text, got in by.items():
        parts = []
        for kind, says in (("read", "leaves out {n} row{s} from outside the block that it reads ({items}), which "
                                    "the build moved ahead of the start capture"),
                           ("slot", "also counts the issue slot of {n} row{s} the build moved out of it ({items})")):
            n = len(got[kind])
            if n:
                parts.append(says.format(n=n, s="" if n == 1 else "s", items="; ".join(got[kind])))
        out.append(f"{text} " + ", and ".join(parts))
    return out


def _guard(text: str) -> Set[str]:
    m = _GUARD_RE.match(text)
    return {f"{m.group(1)}{m.group(2)}"} if m else set()


class _Pin(Exception):
    """A moved row that has to stay after all (a fold no control word holds, or a raw word after it)."""

    def __init__(self, row: int, why: str):
        super().__init__(why)
        self.row, self.why = row, why


def hoist_plan(w: Window, texts: List[str], *, labels: Dict[str, int], block_texts: List[str], gone: Set[int],
               rw: Callable[[str], Optional[Tuple[Set[str], Set[str]]]],
               replaced: Set[int] = frozenset(), keep: Set[int] = frozenset(),
               controls: Optional[List[Optional[Tuple[int, int]]]] = None,
               tail: Optional[Tuple[int, int]] = None,
               readers: Optional[Dict[int, int]] = None, raw_heads: Set[int] = frozenset(),
               landing: Optional[Dict[Any, Any]] = None, stays: Optional[Dict[int, str]] = None,
               folds: Optional[Callable[[List[int]], Dict[int, str]]] = None,
               junctions: Optional[List[Dict[str, Any]]] = None) -> List[int]:
    """The rows of ``w`` to move to the front of its open block, in program order: every row of the window
    that is not the body's and can move, less ``gone`` (rows the patch deletes anyway). A row that cannot move stays
    where it is, and the rows after it that move pass it; ``prove`` counts it and says so in one note (a
    row between the captures that is not the body's never stops the build).
    ``stays`` collects each row that stays, with the reason.

    ``texts``/``labels``: the function's rows and labels (matcher.FunctionRows); ``block_texts``: the open
    block's bound rows, which replace its marker loop and which every moved row passes; ``rw(text)``:
    (registers read, registers written), or None when the register model cannot name them; ``controls``: each
    row's (stall, yield) and ``tail`` the open block's last row's, to check that each delete's controls can
    be read (None: unchecked). ``replaced``: rows of a
    block inside the body, which its bound rows replace and no row moves above; ``keep``: rows the patch must
    keep where they are (a call's return point, a jump table's case head, the target of a branch to a block's
    end); ``readers`` collects, for each moved row that a body row reads, the first such body row;
    ``raw_heads``: the first rows of blocks inside the body whose first bound row is a raw word, which a delete
    may not touch; ``junctions`` holds the real model results populated by ``folds``;
    ``landing`` collects retained extra delay sites and, under "tail", the open
    block's last row's model stall."""
    def regs(units: Set[str]) -> str:
        return ", ".join(sorted(units, key=lambda u: (re.sub(r"\d", "", u), int(re.sub(r"\D", "", u) or 0))))

    if all(i in w.body or i in gone or i in replaced for i in range(w.lo + 1, w.hi)):
        return []
    lo_r, hi_r = w.open_region
    refs: Dict[str, Set[int]] = {}
    for j, t in enumerate(texts):
        for m in _LABEL_REF_RE.finditer(t):
            refs.setdefault(m.group(1), set()).add(j)
    # a branch into the window from anywhere but the open block's loop, which the patch replaces, lands on the
    # rows a moved row would leave behind; a label nothing names may be an indirect branch's target
    targets = {k for lab, k in labels.items() if w.lo < k < w.hi
               and not (refs.get(lab) and all(lo_r <= j <= hi_r for j in refs[lab]))}

    def named(t: str) -> Optional[Tuple[Set[str], Set[str]]]:
        got = rw(t)
        return None if got is None else (set(got[0]) | _guard(t), set(got[1]))

    def why_not(i: int, fence: Optional[str], passed) -> Optional[str]:
        """Why row ``i`` cannot move above ``passed`` (who, (reads, writes)), or None."""
        t = texts[i]
        root = base_opcode(t)
        if w.at.get(i, (None, None))[1] is None:
            return "the line table gives it no source line, so its moved copy could not carry one"
        if i in keep:
            return ("the patch must keep it where it is (a call's return point, a jump table's case head or the "
                    "target of a branch to a block's end)")
        if os.path.basename(w.at[i][0] or "") != w.name:
            return f"its line is in {w.at[i][0]}, not {w.name}, so its moved copy could not carry it"
        if root not in MOVABLE_ROOTS:
            return (f"it is a {root}, and only a constant load or register arithmetic moves, since they touch no "
                    "memory but the read-only constant bank, no control flow and no clock")
        if fence is not None:
            return f"{fence}, and no row moves above it"
        got = named(t)
        if got is None:
            return "the register model cannot name every register it reads and writes"
        reads, writes = got
        for who, sets in passed:
            if sets is None:
                return f"the register model cannot name every register {who} reads and writes"
            if reads & sets[1]:
                return f"it reads {regs(reads & sets[1])}, which {who} writes"
            if writes & (sets[0] | sets[1]):
                return f"it writes {regs(writes & (sets[0] | sets[1]))}, which {who} reads or writes"
        return None

    pinned: Dict[int, str] = {}
    while True:
        passed: List[Tuple[str, Optional[Tuple[Set[str], Set[str]]]]] = [
            (f"the open block's row '{t}'", named(t)) for t in (re.sub(r"^\{[^}]*\}\s*", "", x) for x in block_texts)]
        fence: Optional[str] = None
        moved: List[int] = []
        body_sets: Dict[int, Optional[Tuple[Set[str], Set[str]]]] = {}
        held: Dict[int, str] = {}
        for i in range(w.lo + 1, w.hi):
            if i in targets and fence is None:
                fence = f"row {i} is a branch target"
            if i in replaced:
                # the block's bound rows are not ptxas's, so nothing here names what they touch
                fence = fence or f"a block inside the body replaces row {i}"
                continue
            if i in gone:
                continue
            t = texts[i]
            if i in w.body:
                if fence is None and _TRANSFER_RE.match(t):
                    fence = f"the body's row {i} '{t}' may branch"
                body_sets[i] = named(t)
                passed.append((f"the body's row {i} '{t}'", body_sets[i]))
                continue
            why = pinned.get(i) or why_not(i, fence, passed)
            if why is None:
                moved.append(i)
                body_sets[i] = named(t)
                continue
            # it stays, so a row after it that moves passes it, and a branch of its own fences the rest
            held[i] = why
            if fence is None and _TRANSFER_RE.match(t):
                fence = f"ptxas's row {i} '{t}' may branch"
            passed.append((f"ptxas's row {i} '{t}'", named(t)))
        try:
            if folds is not None:
                held_folds = folds(moved)
                if held_folds:
                    culprit = next((m for m in moved if m in held_folds), moved[-1] if moved else None)
                    if culprit is not None:
                        raise _Pin(culprit, held_folds.get(culprit, "a neighbouring delete must stay"))
            dead = set(moved) | gone
            for m in moved:
                # the delete keeps the row after it, which by then is the next row still there
                succ = next((j for j in range(m + 1, w.hi) if j not in dead), w.hi)
                if succ in raw_heads:
                    raise _Pin(m, f"the row after it would be the raw word that starts the block at row {succ}, "
                                  "which a delete never changes")
            lands, tail_fold = ((_check_folds(w, moved, gone, controls, tail, _Pin, replaced=replaced,
                                             junctions=junctions))
                                if moved and controls is not None and tail is not None else ({}, None))
        except _Pin as e:
            pinned[e.row] = e.why
            continue
        break
    if readers is not None:
        for m in moved:
            # the first body row that reads what the moved row wrote, before another row writes it over
            left = set(body_sets[m][1])
            for b in sorted(body_sets):
                if b <= m or b not in w.body or body_sets[b] is None or not left:
                    continue
                if body_sets[b][0] & left:
                    readers[m] = b
                    break
                left -= body_sets[b][1]
    if landing is not None and lands:
        last_body = max((i for i in w.body if i not in gone), default=None)
        for m, r in lands.items():
            landing[m] = ("start" if r is None else "last" if r == last_body else
                          ("body", r) if r in w.body else None)
        landing["tail"] = tail_fold
    if stays is not None:
        stays.update(held)
    return moved


def _check_folds(w: Window, moved: List[int], gone: Set[int], controls: List[Optional[Tuple[int, int]]],
                 tail: Tuple[int, int], refuse: Callable[[int, str], InlineSassError],
                 replaced: Set[int] = frozenset(),
                 junctions: Optional[List[Dict[str, Any]]] = None
                 ) -> Tuple[Dict[int, Optional[int]], Optional[bool]]:
    """Read delay landings from the planned folds (removal.plan_folds): each moved row -> the body row
    whose stall may keep its slot's delay, and whether the start capture's last row borders a deletion.

    A body row's landing is provisional: apply-project settles the junction's stall on the filled
    program, and patch._settle_hoisted drops the landing when the shipped stall keeps no extra delay.
    Without the folds, check that legacy callers supplied readable controls, but make no claim about
    retained timing. None denotes the start capture.
    """
    if junctions is not None:
        lands = {}
        tail = None
        for fold in junctions:
            relevant = set(fold['rows']) & set(moved)
            pred = fold['predecessor']
            if pred == w.lo:
                tail = True
            for r in relevant:
                lands[r] = pred if pred != w.lo else None
        return lands, tail
    rows = [None] + list(range(w.lo + 1, w.hi))
    dead = set(moved) | gone
    groups = []
    for k in range(1, len(rows)):
        if rows[k] in dead:
            if groups and groups[-1][-1] == k - 1:
                groups[-1].append(k)
            else:
                groups.append([k])
    lands = {}
    tail_fold = None
    for group in groups:
        p = group[0] - 1
        controls_run = [tail if k == 0 else None if rows[k] in replaced else controls[rows[k]]
                        for k in [p, *group]]
        if any(c is None for c in controls_run):
            culprit = next((rows[k] for k in group if rows[k] in moved), None)
            if culprit is not None:
                raise refuse(culprit, "its control word, or the one of the row before it, could not be read")
            return {}, None
        # Without the model's result there is no basis for a timing note.
    return lands, tail_fold
