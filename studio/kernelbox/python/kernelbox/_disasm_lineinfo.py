"""SASS <-> source line annotation: parses ``nvdisasm -c --print-line-info`` output
(``//## File "kernel.cu", line N`` markers) and folds in the CUDA source so SASS blocks
carry the line they came from. Pure data, outside modal_sandbox, so the MCP server and
tests import it without Modal."""
from __future__ import annotations

import re
from typing import Iterable

# ``//## File "kernel.cu", line 42`` (CUDA 11-13), some toolkits adding ``:col``; the filename
# is whatever NVRTC was given.
_LINE_INFO_RE = re.compile(
    r'^\s*//##\s*File\s+"([^"]+)"\s*,\s*line\s+(\d+)(?::(\d+))?',
    re.IGNORECASE,
)

# The program name NVRTC is given for a source compiled without a path (``nvrtc.nvrtc_compile``),
# which every annotating caller compiles. NVRTC records it joined to the compile's working
# directory, so the line table names ``<cwd>/kernel.cu``; the PTX ``.file`` table gives that path.
# Markers that name any other file come from code inlined from a header, so their line numbers
# index that header, not the source text we hold.
COMPILED_SOURCE_NAME = "kernel.cu"

# PTX line-table directives: ``.file 1 "/abs/kernel.cu"`` (optionally ``, mtime, size``) and
# ``.loc 1 42 9`` (optionally ``, function_name ..., inlined_at ...``).
_PTX_FILE_RE = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]*)"')
_PTX_LOC_RE = re.compile(r'^\s*\.loc\s+(\d+)\s+(\d+)\b')
# NVVM brackets every inline asm statement with these comments. A multi-line asm string gets one
# ``.loc`` per line, numbered from the call site's line onward, so those line numbers count lines
# of the asm string (cuda_fp16's hexp, say), not lines of the source.
_PTX_ASM_BEGIN = "// begin inline asm"
_PTX_ASM_END = "// end inline asm"

# Preprocessor line control (``#line 7 "x.cu"``, or the ``# 7 "x.cu"`` linemarker form) renumbers
# the source, so a marker's line N is then not the source text's physical line N. The check runs on
# text with backslash-newline splices joined (compilers also take blanks between the backslash and the
# newline). A directive starts with ``#``, its digraph ``%:`` or its trigraph ``??=``, preceded on
# its line by blanks only, or by the ``*/`` that closes a comment the directive follows. It is an
# over-approximation, since a ``#`` inside a string or comment counts too, which only turns text off.
_LINE_SPLICE_RE = re.compile(r'\\[ \t\v\f]*(?:\r\n|\r|\n)')
_DIRECTIVE_START_RE = re.compile(r'#|%:|\?\?=')
_DIRECTIVE_BLANKS_RE = re.compile(r'[ \t\v\f]*')
_LINE_CONTROL_NAME_RE = re.compile(r'line(?![A-Za-z0-9_$])|[0-9]')

# ``/*0030*/  HMMA.16816 ...`` or ``/*0x0030*/ ...``
_ADDR_PREFIX_RE = re.compile(r'/\*\s*(?:0x)?([0-9a-fA-F]+)\s*\*/')

# Mirrors ``mcp/tools/build.py``'s ``_SASS_INSTRUCTION_LINE`` so counts agree; duplicated to stay
# dependency-free (``test_disasm_lineinfo`` pins the pair).
_SASS_INSTRUCTION_LINE_RE = re.compile(
    r"(?:^|\s|\*/)\s*[A-Z][A-Z0-9_]{2,}(?:\.[A-Z0-9_]+)*\s",
)

# A rogue 4 KB source line must not blow the response; ``src_line`` still indexes the full text.
_SRC_LINE_TEXT_CAP = 200
# Longer lines collapse to ``...`` so annotated SASS stays under the 1 MiB cap.
_SRC_HEADER_INLINE_CAP = 90


def _src_text_for(source_lines: list[str], line_no: int) -> str | None:
    """The stripped 1-indexed source line, or None out of range."""
    if line_no < 1 or line_no > len(source_lines):
        return None
    text = source_lines[line_no - 1].rstrip()
    text = text.lstrip()
    return text if text else None


def has_line_info_markers(sass_text: str | None) -> bool:
    """Does ``sass_text`` carry a line-info marker? (Cached SASS from before
    ``--print-line-info`` does not.)"""
    if not sass_text:
        return False
    for line in sass_text.splitlines():
        if _LINE_INFO_RE.match(line):
            return True
    return False


def parse_sass_line_info(sass_text: str) -> list[dict]:
    """``--print-line-info`` SASS -> ``{filename, src_line, addr, sass_lines}`` segments in
    order, one per marker. ``addr`` is the first instruction's (None for a marker with none:
    preludes, inlined epilogues); comments and banners are not counted."""
    if not isinstance(sass_text, str) or not sass_text:
        return []
    segments: list[dict] = []
    current: dict | None = None

    for line in sass_text.splitlines():
        marker = _LINE_INFO_RE.match(line)
        if marker is not None:
            if current is not None:
                segments.append(current)
            current = {
                "filename": marker.group(1),
                "src_line": int(marker.group(2)),
                "src_col": int(marker.group(3)) if marker.group(3) else None,
                "addr": None,
                "sass_lines": [],
            }
            continue
        if current is None:
            # The pre-marker preamble belongs to no source line.
            continue
        if not _SASS_INSTRUCTION_LINE_RE.search(line):
            continue
        stripped = line.strip()
        current["sass_lines"].append(stripped)
        if current["addr"] is None:
            am = _ADDR_PREFIX_RE.search(line)
            if am is not None:
                # Always "0x" with leading zeros stripped, so consumers can string-compare.
                hex_digits = am.group(1).lstrip("0") or "0"
                current["addr"] = f"0x{hex_digits.lower()}"
    if current is not None:
        segments.append(current)
    return segments


def _physical_lines(source_text: str) -> list[str]:
    """The source's lines as the compiler counts them: split at ``\\n`` only, because
    ``str.splitlines`` also splits at form feeds, vertical tabs and Unicode separators, which a
    compiler reads as blanks or text. A CRLF line keeps its ``\\r``, which callers strip."""
    lines = source_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def line_control_reason(source_text: str) -> str | None:
    """The reason ``source_text`` cannot be indexed by physical line, or None. It is a carriage
    return outside a CRLF pair, which compilers do not agree on counting, or what may be a
    ``#line`` or ``# N`` directive, or a comment between a directive's ``#`` and its name, which
    this check does not look through."""
    if "\r" in source_text.replace("\r\n", ""):
        return ("the source has a carriage return outside a CRLF pair, so its physical line "
                "numbers are not certain")
    for number, line in enumerate(_physical_lines(_LINE_SPLICE_RE.sub("", source_text)), 1):
        for start in _DIRECTIVE_START_RE.finditer(line):
            before = line[:start.start()]
            if before.strip() and "*/" not in before:
                continue
            name_at = _DIRECTIVE_BLANKS_RE.match(line, start.end()).end()
            if line.startswith("/*", name_at) or _LINE_CONTROL_NAME_RE.match(line, name_at):
                return (f"the source has preprocessor line control (logical line {number}: "
                        f"{line.strip()[:120]}), so the line table's numbers need not be "
                        f"its physical lines")
    return None


class SourceLinesUntrusted(ValueError):
    """The line table cannot be tied to the source text; the message names why."""


def trusted_source_lines(ptx_text: str | None, source_line_count: int,
                         source_name: str = COMPILED_SOURCE_NAME
                         ) -> tuple[str, frozenset[int]]:
    """From the PTX of the same compile -> ``(path, untrusted)``: the path the line table records
    for the compiled source, and the lines of it that some ``.loc`` inside an inline asm statement
    names, which a marker therefore cannot be trusted to mean. Raises ``SourceLinesUntrusted``
    when there is no PTX, when no file or more than one is called ``source_name``, when the inline
    asm brackets do not pair up, or when a ``.loc`` outside inline asm names a line the source does
    not have (the table then does not index this text)."""
    if not ptx_text:
        raise SourceLinesUntrusted(
            "no PTX from the same compile, so lines numbered by inline asm cannot be told "
            "apart from source lines")
    files: dict[int, str] = {}
    locs: list[tuple[int, int, bool]] = []
    in_asm = False
    for line in ptx_text.splitlines():
        stripped = line.strip()
        if stripped == _PTX_ASM_BEGIN or stripped == _PTX_ASM_END:
            if in_asm == (stripped == _PTX_ASM_BEGIN):
                raise SourceLinesUntrusted("the PTX's inline asm brackets do not pair up")
            in_asm = not in_asm
            continue
        if stripped.startswith(".file"):
            m = _PTX_FILE_RE.match(line)
            if m is None:
                raise SourceLinesUntrusted(f"unparsed PTX .file directive: {stripped[:120]}")
            files[int(m.group(1))] = m.group(2)
        elif stripped.startswith(".loc"):
            m = _PTX_LOC_RE.match(line)
            if m is None:
                raise SourceLinesUntrusted(f"unparsed PTX .loc directive: {stripped[:120]}")
            locs.append((int(m.group(1)), int(m.group(2)), in_asm))
    if in_asm:
        raise SourceLinesUntrusted("the PTX's inline asm brackets do not pair up")
    named = sorted({path for path in files.values()
                    if path.rsplit("/", 1)[-1] == source_name})
    if len(named) != 1:
        raise SourceLinesUntrusted(
            f"the PTX line table names {len(named)} files called {source_name}, not one")
    path = named[0]
    indexes = {i for i, p in files.items() if p == path}
    untrusted = set()
    for index, line_no, from_asm in locs:
        if index not in indexes or line_no == 0:
            # Line 0 is LLVM's "no source line", for code the compiler made up.
            continue
        if from_asm:
            untrusted.add(line_no)
        elif not 1 <= line_no <= source_line_count:
            raise SourceLinesUntrusted(
                f"the line table names {source_name} line {line_no}, but the source has "
                f"{source_line_count} lines")
    return path, frozenset(untrusted)


def annotate_sass_with_source(sass_text: str,
                              source_text: str | None,
                              *,
                              max_blocks: int = 200,
                              segments: Iterable[dict] | None = None,
                              ptx_text: str | None = None,
                              source_name: str = COMPILED_SOURCE_NAME,
                              ) -> dict:
    """Fold ``source_text`` into ``sass_text`` -> ``{"source_map", "sass_source_annotated",
    "source_text_unavailable"?}``. ``source_map`` holds ``{addr, src_line, src_col?, filename,
    src_text?, sass_count}`` per segment, at most ``max_blocks``; the annotated SASS replaces each
    marker with ``// === <file>:<line>  <src> ===``. Source text is shown only where
    ``trusted_source_lines`` ties a marker to ``source_text`` through ``ptx_text``, the PTX of
    the same compile: the marker names the compiled file at a line no inline asm numbered, and
    the source holds no line control (``line_control_reason``) that renumbers it. Other
    markers (an inlined header, an asm string's lines) keep their file and line with no text,
    and when the PTX ties no line at all, ``source_text_unavailable`` says why. Without source
    only line numbers appear. Pass parsed ``segments`` to skip re-parsing."""
    src_lines = _physical_lines(source_text) if source_text else []
    unavailable = None
    compiled_path, untrusted = None, frozenset()
    if src_lines:
        unavailable = line_control_reason(source_text)
    if src_lines and unavailable is None:
        try:
            compiled_path, untrusted = trusted_source_lines(ptx_text, len(src_lines),
                                                            source_name)
        except SourceLinesUntrusted as exc:
            unavailable = str(exc)

    def snippet_for(filename, line_no):
        if filename != compiled_path or line_no in untrusted:
            return None
        return _src_text_for(src_lines, line_no)

    if segments is None:
        segments = parse_sass_line_info(sass_text)

    source_map: list[dict] = []
    overflow = 0
    for seg in segments:
        if not seg.get("sass_lines"):
            continue
        line_no = seg.get("src_line")
        if not isinstance(line_no, int):
            continue
        if len(source_map) >= max_blocks:
            overflow += 1
            continue
        entry: dict = {
            "addr": seg.get("addr"),
            "src_line": line_no,
            "filename": seg.get("filename"),
            "sass_count": len(seg["sass_lines"]),
        }
        col = seg.get("src_col")
        if col is not None:
            entry["src_col"] = col
        snippet = snippet_for(seg.get("filename"), line_no)
        if snippet is not None:
            entry["src_text"] = snippet[:_SRC_LINE_TEXT_CAP]
        source_map.append(entry)

    annotated_lines: list[str] = []
    for line in sass_text.splitlines():
        marker = _LINE_INFO_RE.match(line)
        if marker is None:
            annotated_lines.append(line)
            continue
        line_no = int(marker.group(2))
        snippet = snippet_for(marker.group(1), line_no)
        loc = f"{marker.group(1)}:{line_no}"
        if marker.group(3):
            loc = f"{loc}:{marker.group(3)}"
        if snippet is None:
            annotated_lines.append(f"// === {loc} ===")
        else:
            short = (snippet
                     if len(snippet) <= _SRC_HEADER_INLINE_CAP
                     else snippet[:_SRC_HEADER_INLINE_CAP - 3] + "...")
            annotated_lines.append(f"// === {loc}  {short} ===")
    annotated = "\n".join(annotated_lines)

    out: dict = {
        "source_map": source_map,
        "sass_source_annotated": annotated,
    }
    if unavailable is not None:
        out["source_text_unavailable"] = unavailable
    if overflow:
        out["source_map_truncated"] = True
        out["source_map_overflow"] = overflow
    return out
