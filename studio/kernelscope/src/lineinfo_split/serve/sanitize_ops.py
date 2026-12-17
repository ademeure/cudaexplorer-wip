"""compute-sanitizer for /api/sassrun: the fault, mapped to SASS.

A boundary's ``CUDA_ERROR_ILLEGAL_ADDRESS`` says only that the kernel faulted;
compute-sanitizer names the access, the thread and the byte offset into the
function, which KernelScope maps to one SASS instruction and, with line info, a
source line. :func:`normalize_request` reads the ``sanitize`` key and
:func:`annotate` places each fault; the run itself is an ordinary sassrun
dispatch with ``sanitizer`` on the item.
"""
from __future__ import annotations

import re
from typing import Optional

# Mirror of kernelbox.run_sanitizer.TOOLS: the serve does not depend on
# kernelbox, and this request refusal must work with no worker in reach.
TOOLS = ("memcheck", "racecheck", "synccheck", "initcheck")

_WINDOW = 3

# Per-launch watchdog floor for a sanitized run, which is much slower: the
# ordinary floor would call a hang where the tool was about to name the fault.
# The dispatch must fit the MCP server's 120 s gpu_task_timeout_s: worker start
# 30 s (kernelbox.run_sanitizer.START_TIMEOUT_S) + launch 40 s + teardown 20 s
# (kernelbox.run_sanitizer.WORKER_SHUTDOWN_S) = 90 s, so a sanitized compare (two items) refuses.
SANITIZE_TIMEOUT_S = 40.0

COMPARE_REFUSAL = (
    "'sanitize' runs one side at a time: an instrumented launch spends up "
    "to 90 s of the dispatch's 120 s deadline (worker start + the slow "
    "launch + the tool writing its summary), and a compare would need two "
    "of those in one dispatch — it would time out with no report, which is "
    "the one outcome this feature exists to avoid. Run the side you want "
    "to debug alone: post the same body with \"compare\": false (and the "
    "patch_id you suspect), then read the fault.")


class RequestError(ValueError):
    """A malformed ``sanitize`` key: a 400, never a run."""


def normalize_request(raw) -> Optional[dict]:
    """``body["sanitize"]`` -> ``{"tool": str}`` or None (``true`` is memcheck).
    Anything unrecognised refuses: "no faults" must never mean the tool never ran."""
    if raw is None or raw is False:
        return None
    if raw is True:
        return {"tool": "memcheck"}
    if isinstance(raw, str):
        raw = {"tool": raw}
    if not isinstance(raw, dict):
        raise RequestError(
            "'sanitize' must be true, a tool name, or "
            '{"tool": "memcheck"|"racecheck"|"synccheck"|"initcheck"}')
    tool = raw.get("tool", "memcheck")
    if tool not in TOOLS:
        raise RequestError(
            f"'sanitize.tool' must be one of {list(TOOLS)}, got {tool!r}")
    return {"tool": tool}


def annotate(report, *, cubin_bytes: Optional[bytes] = None,
             cubin_path: Optional[str] = None,
             symbol: Optional[str] = None) -> Optional[dict]:
    """Add ``fault["sass"]`` (``{func, idx, addr, text, file, line, context}``)
    to every fault with a known ``pc_offset``; one that cannot be placed gets a
    ``sass_note`` saying why."""
    if not isinstance(report, dict):
        return report
    faults = report.get("faults")
    if not isinstance(faults, list) or not faults:
        return report
    if not any(isinstance(f, dict) and f.get("pc_offset") is not None
               for f in faults):
        return report

    insns, why = _disasm(cubin_bytes=cubin_bytes, cubin_path=cubin_path)
    if insns is None:
        for f in faults:
            if isinstance(f, dict) and f.get("pc_offset") is not None:
                f["sass_note"] = why
        return report

    by_func = {}
    for ins in insns:
        by_func.setdefault(ins.func, []).append(ins)
    for rows in by_func.values():
        rows.sort(key=lambda i: i.addr)

    for f in faults:
        if not isinstance(f, dict):
            continue
        pc = f.get("pc_offset")
        if pc is None:
            continue
        rows, note = _rows_for(by_func, symbol, f.get("function"))
        if rows is None:
            f["sass_note"] = note
            continue
        # in range or not at all: past the end means another function, and
        # pinning it here would show a plausible, wrong instruction
        if pc > rows[-1].addr:
            f["sass_note"] = (
                f"offset 0x{pc:x} is past the end of {rows[-1].func} "
                f"(0x{rows[-1].addr:x}) — the fault is in another "
                "function, and this cubin does not say which")
            continue
        hit = next((k for k, ins in enumerate(rows) if ins.addr == pc), None)
        if hit is None:
            # between two addresses: the instruction it falls inside
            prev = [k for k, ins in enumerate(rows) if ins.addr <= pc]
            if not prev:
                f["sass_note"] = (
                    f"offset 0x{pc:x} is before the first instruction of "
                    f"{rows[0].func if rows else '?'}")
                continue
            hit = prev[-1]
            f["sass_approx"] = True
        lo = max(0, hit - _WINDOW)
        hi = min(len(rows), hit + _WINDOW + 1)
        f["sass"] = {
            "func": rows[hit].func,
            "idx": rows[hit].idx,
            "addr": rows[hit].addr,
            "text": rows[hit].sass,
            "file": rows[hit].file,
            "line": rows[hit].line,
            "context": [{"idx": r.idx, "addr": r.addr, "text": r.sass,
                         "file": r.file, "line": r.line,
                         "fault": (k + lo) == hit}
                        for k, r in enumerate(rows[lo:hi])],
        }
    return report


LINE_NOTE = ("file:line here is your source's line; split_line is the line "
             "of the build's split copy, which the tool's own text (kind, "
             "lines, raw_tail) still prints")


def original_lines(report, artifact, *, symbol: Optional[str] = None):
    """Every ``{file, line}`` of ``report`` mapped to the user's source.

    The cubin's line info names the split copy (one statement per line), so
    the tool would cite line 42 of a 20-line file. Project-file locations map
    through the artifact as the source pane does (provenance.make_resolver):
    ``line`` becomes the user's and ``split_line`` keeps the split one. Glue
    gets ``line: None``, toolkit headers keep theirs, and an unreadable
    artifact leaves the report as it is. The map is the current source, so a
    rebuild during the run would map through new text; the split line stays
    to check against."""
    if not isinstance(report, dict) or not isinstance(artifact, dict):
        return report
    faults = report.get("faults")
    if not isinstance(faults, list) or not faults:
        return report
    from .. import provenance
    if artifact.get("schema") != provenance.ARTIFACT_SCHEMA:
        return report
    fns = artifact.get("functions")
    fns = fns if isinstance(fns, dict) else {}
    memo = {}

    def listing_of(func):
        """``(resolve, {addr: row})`` of the faulting function."""
        key = func if func in fns else (symbol if symbol in fns else None)
        if key not in memo:
            listing = (fns.get(key) or {}).get("split_insns") if key else None
            listing = listing if isinstance(listing, list) else []
            ctx = provenance.ui_context(artifact, listing)
            by_addr = {r["addr"]: r for r in listing
                       if isinstance(r, dict) and isinstance(r.get("addr"), int)
                       and not isinstance(r.get("addr"), bool)
                       and r.get("label") is None}
            memo[key] = (provenance.make_resolver(**ctx), by_addr)
        return memo[key]

    changed = [False]

    def remap(loc, func, addr=None):
        if not isinstance(loc, dict) or "split_line" in loc:
            return
        line = loc.get("line")
        if not isinstance(loc.get("file"), str) or isinstance(line, bool) \
                or not isinstance(line, int):
            return
        resolve, by_addr = listing_of(func)
        row = by_addr.get(addr) if isinstance(addr, int) else None
        if (isinstance(row, dict) and row.get("file") == loc["file"]
                and row.get("line") == line):
            # a listing row: its own attribution, as the source pane maps it
            fr = provenance.primary_of(row, resolve) or {}
        else:
            fr = resolve({"file": loc["file"], "line": line})
        if fr.get("ambiguous"):
            # several project files share the name: no user line is known
            loc["line"], loc["split_line"] = None, line
            changed[0] = True
            return
        src = fr.get("source")
        if not isinstance(src, dict) or src.get("library"):
            return                      # not a split project file
        shown = fr.get("shown")
        loc["line"] = (shown if isinstance(shown, int)
                       and not isinstance(shown, bool) else None)
        loc["split_line"] = line
        changed[0] = True

    for f in faults:
        if not isinstance(f, dict):
            continue
        sass = f.get("sass") if isinstance(f.get("sass"), dict) else None
        func = sass.get("func") if sass else None
        # the tool's own location is the instruction ``sass`` placed: same listing row
        remap(f.get("source"), func, f.get("pc_offset"))
        for other in f.get("also_at") or ():
            if isinstance(other, dict):
                remap(other.get("source"), func, other.get("pc_offset"))
        if sass:
            remap(sass, func, sass.get("addr"))
            for row in sass.get("context") or ():
                remap(row, func, row.get("addr"))
    if changed[0]:
        report["line_note"] = LINE_NOTE
    return report


def _rows_for(by_func, symbol, reported):
    """The faulting function's rows. The reported name wins over the launched
    symbol: the offset is relative to the function containing the fault, which
    can be a non-inlined ``__device__`` helper. The launched symbol is the
    fallback when the tool names nothing this cubin holds."""
    if reported:
        head = str(reported).split("(")[0].strip()
        if head:
            # exact demangled match first: `foo` must not also hit `foo_helper`
            exact = [f for f in by_func if _demangled_head(f) == head]
            if len(exact) == 1:
                return by_func[exact[0]], None
            cands = [f for f in by_func if head in f]
            if len(cands) == 1:
                return by_func[cands[0]], None
            if len(cands) > 1:
                return None, (f"the tool named {reported!r} and this cubin "
                              f"holds {len(cands)} functions matching it — "
                              "nothing here says which")
            # an unknown name falls through to the launched symbol, which ran
    if symbol and symbol in by_func:
        return by_func[symbol], None
    if len(by_func) == 1:
        return next(iter(by_func.values())), None
    return None, (f"cannot tell which of {len(by_func)} functions in this "
                  f"cubin the fault is in (reported {reported!r})")


def _demangled_head(mangled):
    """``_Z10add_kernelPfi`` -> ``add_kernel``, a plain name unchanged: just
    enough Itanium to read the first identifier, without a subprocess per fault."""
    m = re.match(r"^_Z(\d+)", str(mangled))
    if not m:
        return str(mangled)
    n = int(m.group(1))
    start = m.end()
    return str(mangled)[start:start + n]


def _disasm(*, cubin_bytes, cubin_path):
    """``(instructions, None)`` or ``(None, why)``."""
    from .. import nvtools, toolbox
    try:
        if cubin_bytes is not None:
            with toolbox.tool_copy(cubin_bytes, prefix="kscope_san_", suffix=".cubin") as path:
                insns = nvtools.disasm(path)
        elif cubin_path:
            insns = nvtools.disasm(cubin_path)
        else:
            return None, "no cubin to disassemble"
        return [i for i in insns if i.addr >= 0], None
    except Exception as exc:
        return None, (f"could not disassemble the executed cubin to place "
                      f"the fault: {type(exc).__name__}: {exc}")


# what a clean tool cannot see on a run that ran: buffers share arenas, and memcheck bounds a
# shared access by the block's window; initcheck checks global memory, all of it written first
MEMCHECK_ARENA_NOTE = ("; it flags only accesses outside every allocation "
                       "and outside the block's shared window, so an overrun "
                       "into a neighbouring buffer of the run's arena, or past "
                       "a shared array, passes unseen")
INITCHECK_NOTE = ("; it checks global memory only, and every plan buffer is "
                  "written before the launch, so it flags only reads of "
                  "memory the kernel mallocs itself")
_CLEAN_NOTES = {"memcheck": MEMCHECK_ARENA_NOTE, "initcheck": INITCHECK_NOTE}


def headline(report, *, failed: bool = True) -> Optional[str]:
    """One sentence for the error banner. On a run that ``failed``, a clean
    report means the tool did not see the fault."""
    if not isinstance(report, dict):
        return None
    status = report.get("status")
    if status == "unavailable":
        return ("compute-sanitizer is not installed on the GPU worker — "
                "the kernel ran unsanitized")
    if status == "unsupported":
        return ("this kernelbox MCP server ignored the sanitizer request "
                "— the kernel ran unsanitized")
    if status == "not_run":
        return "nothing was dispatched, so the sanitizer never ran"
    faults = report.get("faults") or []
    if not faults:
        n = report.get("error_count")
        if n == 0:
            tool = report.get("sanitizer_tool", "memcheck")
            if not failed:
                return f"{tool} found no errors" + _CLEAN_NOTES.get(tool, "")
            return (f"{tool} found no "
                    "errors — the fault is not a bad access this tool sees")
        return None
    first = faults[0]
    where = ""
    sass = first.get("sass") if isinstance(first, dict) else None
    if isinstance(sass, dict):
        where = f" at {sass['text']}"
        if sass.get("line") or sass.get("split_line"):
            where += f" ({_file_line(sass)})"
    elif isinstance(first, dict) and isinstance(first.get("source"), dict):
        where = f" at {_file_line(first['source'])}"
    extra = ("" if len(faults) == 1
             else f" (+{len(faults) - 1} more)")
    kind = first.get("kind") if isinstance(first, dict) else str(first)
    # racecheck's header already holds the location
    kind = str(kind).split(" at ")[0].rstrip()
    return f"{kind}{where}{extra}"


def _file_line(loc: dict) -> str:
    """``file:line`` in the user's source, or the split copy's line when it holds no user line."""
    f = loc.get("file") or "?"
    if loc.get("line") is None and loc.get("split_line") is not None:
        return f"{f} split line {loc['split_line']}"
    return f"{f}:{loc.get('line')}"
