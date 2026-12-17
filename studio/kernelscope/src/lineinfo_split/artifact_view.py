"""One projection of a build's artifact, :func:`view_of`: the fields the page draws its Source and SASS panes from,
and nothing else.

A visitor's compile-only build answers with it (serve/guest_build.py), and a share link stores it, so a stranger's
build and a shared build reach the page in one shape. It keeps what the Source and SASS panes draw: the files with
their split text and line map, the split's parts, and for each function its split and plain-lineinfo rows, its
attribution and its flow (the SASS pane's columns and tail), an inline-SASS build's blocks, and the few top-level
facts the panes and the proof badge read. It leaves out what they do not draw: the register map, the latency model,
the PTX, the build's notes, the proof's note, the library files and anything else a build records, which may name a
server path.

It is a closed schema at every level. Each record (a JSON object) is cut to the keys its spec below lists, whatever
depth it sits at: the rows' inline frames, the attribution counts, a flow's blocks, notes and flags. A value a spec
does not describe as a record is kept only when it holds no record at all (a string, a number, or lists of them, as
a flow's per-row columns are), so a field a later build adds, at any depth, stays out until someone lists it. A key
that holds a line, a column, an offset or an index (a spec's ``whole`` keys) is kept only as a whole number or None,
as a build writes it, and :func:`bad_number` names the first that is not, by which a pack import refuses the artifact
(serve/store_ops.py). The page renders every string in a view as text (webui/browserkernel.js).
"""
from __future__ import annotations


#: the spec of a key that holds a line, a column, an offset or an index: a whole number (an int, never a bool, that a
#: JavaScript number holds exactly) or None, and nothing else
_WHOLE = object()
_MAX_WHOLE = 2 ** 53 - 1


def _record(*plain, whole=(), **nested) -> dict:
    """A record's spec: its ``plain`` keys hold no record, its ``whole`` keys a whole number or None (_WHOLE), and
    each of its ``nested`` keys holds the spec given."""
    return {**dict.fromkeys(plain), **dict.fromkeys(whole, _WHOLE), **nested}


class _ByName:
    """The spec of a record keyed by names the build chose (its functions, a flow's registers), each value cut to
    ``spec`` (None: a value that holds no record)."""

    def __init__(self, spec=None):
        self.spec = spec


#: a row's inline frame, which names its header by its library label (cuda/std/...), with its line in the split text
FRAME = _record("file", "part", whole=("line", "src_line", "split_line"))
#: a SASS row, of the split listing or the plain-lineinfo one; ``plain`` marks a quick build's row on its statement
#: line, which the page draws apart (pipeline_rows.mark_plain)
INSN = _record("addr", "sass", "ic", "file", "part", "dests", "srcs", "label", "inline", "deep_file", "plain",
               whole=("idx", "line", "src_line", "split_line", "deep_line"), inline_frames=[FRAME])
#: what the SASS pane's columns, its tail and its posted analyses (serve/sass_pane_ops.py) read of a flow
FLOW = _record("schema", "edges", "calls", "ctrl", "regs", "live_counts", "rw", "raw_deps", "raw_deps_xcall",
               "sb_deps", blocks=[_record("id", "first", "last", "label", "loop_header")],
               cfg_notes=_record("bra_unresolved", "term_indirect", "missing_ic"),
               flags=_record("indirect_branch_unresolved", "unreachable_blocks", "reserved_barriers"),
               live=_ByName())
#: a function: its split rows, its plain-lineinfo rows (the plain lineinfo view), its attribution counts
#: (pipeline_rows._attribution_stats), its flow, and a quick split's counts for the quick-split badge
FUNCTION = _record(split_insns=[INSN], orig_insns=[INSN], flow=FLOW,
                   attribution=_record("insns", "part_mapped", "line_only_library", "line_only_project",
                                       "line_only_ambiguous", "line_unknown", "none", "line_is_none",
                                       "line_disagrees_with_origin"),
                   quick=_record("rows", "split", "plain", "identical"))
#: a file, with the producer's stamp when a #line makes its numbers unplaceable (the page then places no row there)
FILE = _record("path", "orig_source", "split_source", "line_map",
               line_numbers_unknown=_record("directive", "file", "names", "repeats", whole=("line",)))
PART = _record("file", "text", "op", "dtype", "defined_name", "reads", "read_by", "alias", "arith", "assign", "cast",
               "cond", "decl", "load", "temp", "fused_from", "fused_into",
               whole=("part_idx", "out_line", "logical_line", "start_line", "start_col", "start_off", "end_line",
                      "end_col", "end_off", "op_start_off", "op_end_off"))
#: the proof's verdict and its per-function counts; its note, which explains the proof in the build's own words and
#: may name a server path, stays out (view_of carries what an old build's note said of its mode)
EQUIVALENCE = _record("identical", functions=[_record("func", "orig_count", "split_count")])
#: an inline-SASS build's blocks, as the Source pane draws them (serve/inline_sass_build.py _summary): each file's
#: block spans (its `{` and `}` lines), their manifest ids and edge rows, the split lines that hold only glue and
#: those a binder owns, and ``patched``, set when the rows are the patched program's (a visitor's guest build)
INLINE_SASS = _record("blocks", "compiled_out", "glue_keys", "binder_keys", "restored", "patched",
                      files=_ByName(_record("blocks", "marked_sha256")), spans=_ByName(), span_ids=_ByName(),
                      span_edges=_ByName())
#: the artifact's own facts the page reads: its identity, the proof badge's (verified, verbatim, quick,
#: equivalence) and the status chip's (ptxas_opt, the statement counts), and the levels above
TOP = _record("schema", "kernel", "arch", "ptxas_opt", "lineinfo_mode", "compiled", "verified", "verbatim", "quick",
              "verify_scope", "stmts_transformed", "stmts_skipped", "cubin_sha256", "orig_source", "split_source",
              equivalence=EQUIVALENCE, files=[FILE], parts=[PART], functions=_ByName(FUNCTION),
              inline_sass=INLINE_SASS)

_LIST = (list, tuple)
_SCALARS = frozenset((str, int, float, bool, type(None)))


def _whole(value) -> bool:
    """Whether ``value`` is what a _WHOLE key may hold: None, or an int (never a bool) within +-(2**53 - 1)."""
    return value is None or (type(value) is int and -_MAX_WHOLE <= value <= _MAX_WHOLE)


def _plain(value) -> bool:
    """Whether ``value`` holds no record: a scalar, or a list of plain values. A list of scalars, as most of a flow's
    per-row columns are, is passed by one type check per item, in a loop that calls no Python function."""
    if isinstance(value, _LIST):
        return all(map(_SCALARS.__contains__, map(type, value))) or all(map(_plain, value))
    return not isinstance(value, dict)


def _cut(value, spec):
    """``value`` cut to ``spec``: a record (a dict spec or a _ByName) keeps its described keys and None stays None, and
    a list of records (a one-item list spec) keeps its records. A key whose spec is None keeps its value only when the
    value holds no record (_plain); a scalar, which most are, is kept at one type check. A _WHOLE key keeps its value
    only when it is a whole number or None (_whole)."""
    if isinstance(spec, list):
        return [_cut(x, spec[0]) for x in value if isinstance(x, dict)] if isinstance(value, _LIST) else []
    if value is None:
        return None
    if not isinstance(value, dict):
        return {}
    pairs = (((k, v, spec.spec) for k, v in value.items()) if isinstance(spec, _ByName)
             else ((k, value[k], sub) for k, sub in spec.items() if k in value))
    out = {}
    for k, v, sub in pairs:
        if sub is _WHOLE:
            if _whole(v):
                out[k] = v
        elif sub is not None:
            out[k] = _cut(v, sub)
        elif type(v) in _SCALARS or _plain(v):
            out[k] = v
    return out


def view_of(artifact: dict) -> dict:
    """The closed projection of ``artifact`` (an artifact@1) that a guest build answers and a share link stores. A
    build from before artifacts said ``verbatim`` (verify "off", the source as written) says so only in its proof's
    note, which the view leaves out, so the view says ``verbatim`` for it (versions.is_verbatim), and the page draws
    it as it drew it from the note."""
    view = _cut(artifact, TOP) or {}
    if not view.get("verbatim"):
        from . import versions                 # the item store's one reader of the mode, read late: it imports much
        if versions.is_verbatim(artifact):
            view["verbatim"] = True
    return view


def bad_number(artifact) -> str | None:
    """Where ``artifact`` holds a line, a column, an offset or an index (a _WHOLE key) that is not a whole number, as a
    path such as ``parts[3].out_line``, or None when every one is whole, None or absent. :func:`view_of` leaves such a
    value out, and a pack import refuses the artifact (serve/store_ops.py)."""
    return _first_bad(artifact, TOP, "")


def _first_bad(value, spec, where: str) -> str | None:
    """bad_number below ``where``, read as _cut reads ``value``. A record keyed by names the build chose is named by
    its position (``functions[0]``), so the path holds no name and no value the artifact chose."""
    if isinstance(spec, list):
        for i, item in enumerate(value if isinstance(value, _LIST) else ()):
            bad = _first_bad(item, spec[0], f"{where}[{i}]")
            if bad:
                return bad
        return None
    if not isinstance(value, dict):
        return None
    if isinstance(spec, _ByName):
        pairs = ((f"{where}[{i}]", v, spec.spec) for i, v in enumerate(value.values()))
    else:
        pairs = ((f"{where}.{k}" if where else k, value[k], sub) for k, sub in spec.items() if k in value)
    for at, v, sub in pairs:
        if sub is _WHOLE:
            if not _whole(v):
                return at
        elif sub is not None:
            bad = _first_bad(v, sub, at)
            if bad:
                return bad
    return None
