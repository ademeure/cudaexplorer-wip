"""The inline SASS reference as data: every word a ``__sass__`` block and its neighbours can hold, every
refusal code, and a short example kernel per topic. Three readers share it: the web UI's reference page
(webui/sassref.html, through ``GET /api/inline_sass_reference.js``), the JSON route ``GET
/api/inline_sass_reference`` and the agent text (``agent_text`` at ``GET /api/inline_sass_reference.txt``, whose
two parts are MCP ``help {topic: "inline_sass_reference"}`` and ``help {topic: "inline_sass_refusals"}``).

The vocabulary comes from the engine's own tables (syntax.ROLES, WIDTH_SUFFIX, OPTION_WORDS,
BLOCK_SCHED_MODES, vsass.VREG_CLASSES, the control-span limits, errors.STAGE_CODES, force.FORCEABLE, ...),
and the UTC operand widths from the width check itself (vsass_widths.width_fn on the schema's rows); only the
plain words about each item are written here. tests/test_sassref_coverage.py fails when the engine
reads or raises a word this module has no entry for, or when an entry names a word the engine no longer
has, and tests/test_sassref_examples.py builds every example."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from rsi_core.sass_text import split_operands

from . import arrays as _arrays

SCHEMA = "kernelscope/inline_sass_reference@1"

# The page's sections, in the order the tables show them. `id` is the anchor of the section; an entry's
# anchor is "<section>-<name>" (anchor()).
SECTIONS: Tuple[Dict[str, str], ...] = (
    {"id": "constructs", "title": "Constructs in CUDA source",
     "blurb": "The CUDA Explorer words you write in a .cu file, outside any block body."},
    {"id": "binder", "title": "Binders",
     "blurb": "What a block reads and writes, in the parentheses after __sass__."},
    {"id": "width", "title": "Width suffixes",
     "blurb": "A binder's size, written right after its role, as in in_64(p). Optional up to 16 bytes, "
              "where the size comes from the variable's type; a 32-byte binder needs _2x128."},
    {"id": "option", "title": "Block options",
     "blurb": "Words in the binder list that change how the block builds."},
    {"id": "preset", "title": "Scheduling presets",
     "blurb": "What sched(...) takes: how the rows you leave unpinned get their stalls and scoreboards."},
    {"id": "operand", "title": "Operands",
     "blurb": "How a row names a binder, a register, the memory descriptor or a label."},
    {"id": "reg", "title": "Virtual register classes",
     "blurb": "Scratch registers the tool allocates. One name is one register, or one aligned group, for the "
              "whole block."},
    {"id": "span", "title": "Control span fields",
     "blurb": "The fields of a control span such as {S4 Y W0 R- B1}, which pins one row's control bits."},
    {"id": "directive", "title": "Directives",
     "blurb": "Rows that start with a dot (Timeline marks and raw instruction words), and the preprocessor "
              "conditionals."},
    {"id": "flow", "title": "Control flow",
     "blurb": "Which branch, exit and barrier rows a block may hold, and why the others stay in CUDA."},
    {"id": "stage", "title": "Refusal stages",
     "blurb": "The step that refused. A refusal names its stage and a code, and the code says what to fix."},
    {"id": "refusal", "title": "Refusal codes",
     "blurb": "Every code a build can refuse with, what it means and how to fix it."},
)


def anchor(section: str, name: str) -> str:
    """The page anchor of one entry: no space, so it survives a URL fragment as written."""
    return f"{section}-{name}".replace(" ", "_")


# ---------------------------------------------------------------- the words, by section
# Each value: (syntax as written, what it does in one to three plain sentences, a one-line example).

CONSTRUCTS: Dict[str, Tuple[str, str, str]] = {
    "__sass__": (
        "__sass__(binders) { SASS rows } else { CUDA }",
        "Hand-written SASS rows that go into the compiled kernel at this spot. Each binder names a CUDA "
        "variable, and the rows use the register that holds it. The else body is optional plain CUDA that "
        "says what the rows compute.",
        "__sass__(in(a), in(b), out(r)) { FADD $r, $a, $b }"),
    "__trace_diff__": (
        "__trace_diff__(binders) { CUDA path A } else { CUDA path B }",
        "Two plain CUDA versions of one step. A build ships the first, and a block trace runs both on the "
        "same inputs and compares the bound values. Nothing is patched, so it works on every arch.",
        "__trace_diff__(in(x), out(y)) { y = 1.0f / sqrtf(x); } else { y = rsqrtf(x); }"),
    "__trace__": (
        "__trace__(a, b, ...);",
        "Records the named values in a CUDA trace at this point. A normal build turns it into nothing, so "
        "it can stay in the file.",
        "__trace__(acc, i);"),
    "__mark__": (
        "__mark__(\"name\");",
        "Names an instant for the Warp timeline, just before the first SASS row of the next source line "
        "that has rows. It builds to nothing. Inside a block body, write .mark instead.",
        "__mark__(\"loop start\");"),
    "__clk__": (
        "__clk__ { CUDA } · __clk__(\"text\", x, ...) { CUDA } · __clk__(lvalue, x, ...) { CUDA }",
        "Times the plain CUDA body in GPU clock cycles. With no arguments or a string first, one lane per "
        "warp prints the count after the body. With an lvalue first, every thread stores the count there "
        "and nothing prints. Name the values the body works on after the text or the lvalue.",
        "__clk__(\"FFMA x2\", v, b) {\n    v = v * b + b;\n    v = v * b + b;\n}"),
    "__print_cycles__": (
        "__print_cycles__(\"text\", x, ...) { CUDA }",
        "The older name of __clk__. It builds the same way.",
        "__print_cycles__(\"step\", v) {\n    v = v * v;\n}"),
    "__ref__": (
        "__ref__ { reference code } else { new code }",
        "Keeps a reference and a new version in one file. The kernel builds the else branch. "
        "The first branch builds as the reference twin only on request, for example when a run "
        "or comparison asks for the source reference. The else is required. An empty else { } "
        "holds code only the reference runs.",
        "__ref__ { y = erf_gelu(v); } else { y = tanh_gelu(v); }"),
}

ROLES: Dict[str, Tuple[str, str, str]] = {
    "in": (
        "in(x) · in(x = expr)",
        "An input. The block reads the register that holds x and must not write it. With = expr it "
        "declares x from any expression, and nothing is written back.",
        "__sass__(in(a), in(b), out(r)) { FADD $r, $a, $b }"),
    "out": (
        "out(x) · out(x = lvalue)",
        "An output. The block must write every 32-bit unit of x on every path that reaches its end, and "
        "nothing is read in. With = lvalue it declares x and writes it to the lvalue after the block. Use "
        "out rather than inout for a pure result, so CUDA need not give x a value first.",
        "__sass__(in(a), out(r)) { FMUL $r, $a, $a }"),
    "inout": (
        "inout(x) · inout(x = lvalue)",
        "Read and write. The block reads the register that holds x and may write it. With = lvalue it "
        "declares x, reads the lvalue once and writes it back after the block.",
        "__sass__(inout(acc = sum[i]), in(v)) { FADD $acc, $acc, $v }"),
}

WIDTHS: Dict[str, Tuple[str, str, str]] = {
    "_32": ("in_32(x) · out_32(x) · inout_32(x)",
            "The binder is 32 bits (4 bytes), one register.",
            "__sass__(in_32(n), out(r)) { IADD3 $r, $n, 0x1, RZ }"),
    "_64": ("in_64(p) · out_64(p) · inout_64(p)",
            "The binder is 64 bits (8 bytes), an aligned register pair. Bind a pointer this way and "
            "address memory with $p.64.",
            "__sass__(in_64(p), out(r)) { LDG.E $r, desc[AUTO][$p.64] }"),
    "_128": ("in_128(v) · out_128(v) · inout_128(v)",
             "The binder is 128 bits (16 bytes), such as a float4, an aligned quad.",
             "__sass__(in_128(v), out(s)) { FADD $s, $v.x, $v.w }"),
    "_2x32": ("in_2x32(v) · out_2x32(v) · inout_2x32(v)",
              "The binder is 8 bytes read as two 32-bit units, such as a float2.",
              "__sass__(in_2x32(v), out(s)) { FADD $s, $v.x, $v.y }"),
    "_4x32": ("in_4x32(v) · out_4x32(v) · inout_4x32(v)",
              "The binder is 16 bytes read as four 32-bit units.",
              "__sass__(in_4x32(v), out(s)) { FADD $s, $v.0, $v.3 }"),
    "_2x128": ("in_2x128(w) · out_2x128(w) · inout_2x128(w)",
               "The binder is 32 bytes, bound as two 128-bit halves that a row names $w.lo and $w.hi. A "
               "32-byte binder needs this suffix: without it the kernel does not compile.",
               "__sass__(in_2x128(w), in_64(p)) { STG.E.128 desc[AUTO][$p.64], $w.lo }"),
}

ARRAY_BINDER: Tuple[str, str, str] = (
    "in(v[]) · out(v[N]) · inout(v[N] = p)",
    "A whole array as one binder, its length known when the kernel compiles: from v's type with [], or "
    "written as [N], a literal, a #define or a constexpr, which the build checks against the type. With "
    "= p it declares v from a pointer (the length must then be written) or an array, read in and written "
    "back as a scalar's = lvalue is. Rows name its elements $v[0], $v[1] and so on. Every copy of the block "
    "in one compiled function holds the array at one length, so a template's v[N] at two lengths needs a kernel "
    "for each.",
    "__sass__(inout(v[]), in(k)) { FMUL $v[0], $v[0], $k }")

ALIGN_WIDTH: Tuple[str, str, str] = (
    "in_x128(v[]) · out_x128(v[]) · inout_x128(v[N] = p)",
    "An array held as aligned 128-bit groups, so one LDG.E.128 or STG.E.128 moves four 32-bit elements: "
    "$v.q0 is elements 0 to 3 of a float array and $v.d1 its second 64-bit pair. Only an array whose size "
    "is a multiple of 16 bytes takes it.",
    "__sass__(out_x128(acc[]), in_64(p)) { LDG.E.128 $acc.q0, desc[AUTO][$p.64] }")

ARRAY_HELPER: Tuple[str, str, str] = (
    "in_array(N, v) · out_64_array(N, v) · inout_128_array(N, v)",
    "The C++ array v[N] as one binder, with its count written first: out_128_array(4, c) binds float4 c[4] "
    "and is the same binder as out_128(c[4]), for any role and width. A row names an element with a literal "
    "index, $c[0] to $c[3]. N is the array's length (a number, a #define or a constexpr), and the compile "
    "refuses unless c has exactly N elements. It never binds separate variables c0 to c3: declare the array, "
    "or give each variable its own binder.",
    "__sass__(in_128_array(2, rows), in_64(p)) { STG.E.128 desc[AUTO][$p.64], $rows[1] }")

OPTIONS: Dict[str, Tuple[str, str, str]] = {
    "sched": (
        "sched(preset)",
        "Picks the scheduling preset for the rows you leave unpinned. Without it the build uses the "
        "request's preset, then the server's setting, then nvidia_mimicry. Every block of one build must "
        "end up with the same preset, and a block without sched(...) takes the request's, so name it in every "
        "block or in none.",
        "__sass__(sched(conservative), inout(x)) { FADD $x, $x, $x }"),
    "fence": (
        "fence",
        "Puts a block-scope memory fence at both ends of the placeholder code the compiler sees, so the "
        "compiler cannot move nearby memory work across the block. Use it only when the block's memory work "
        "must be ordered against memory work it shares no variable with. It is gone from the built kernel. "
        "A block with an EXIT gets it automatically.",
        "__sass__(fence, in(a), out(r)) { MOV $r, $a }"),
    "force": (
        "force",
        "Builds past the refusals that still leave a runnable kernel, such as a register taken against "
        "liveness or a stall below the floor. Each one becomes a warning, and the build is marked "
        "unverified. Meant for synthetic microbenchmarks.",
        "__sass__(force, in(a), out(r)) { MOV $r, $a }"),
    "no_ldgsts_guard": (
        "no_ldgsts_guard",
        "Ships the block's LDGSTS rows without the three guard rows the build otherwise puts before the "
        "first one. It refuses unless force covers it: the block's force option or the request's.",
        "__sass__(force, no_ldgsts_guard, in(a), out(r)) { MOV $r, $a }"),
    "auto_reuse": (
        "auto_reuse",
        "The build sets the block's .reuse flags itself, on the rows the scheduler fills. A read gets the flag "
        "only when the next row that reads the same slot reads the same register, a few rows later in the same "
        "straight run of code, and when no later row can see a stale value. It adds nothing to a row where you "
        "wrote .reuse (the build's reuse check still judges your own flags), nor to a row with a full control span "
        "or a raw word. Off by default. The result lists each flag it set under sched.reuse_added.",
        "__sass__(auto_reuse, inout(x), in(y)) { FFMA $x, $x, $y, $y }"),
    "arch": (
        "arch(sm_120a)",
        "Names the arch the block's raw .word rows are written for. A block with a .word row needs it, and "
        "a build for another arch refuses.",
        "__sass__(arch(sm_120a), sched(exact)) { .word 0x000fca00000000000000002828297221 }"),
    "clobber": (
        "clobber(R10-R13, UR4, P0-P6)",
        "Lists registers and predicates a raw .word row touches that the tool cannot see in its decode. "
        "Ranges are allowed. A word that moves a whole predicate bank needs the bank listed.",
        "__sass__(arch(sm_120a), sched(exact), clobber(R40, R41)) { .word 0x000fca00000000000000002828297221 }"),
    "cycles": (
        "cycles(t) · cycles(t = lvalue)",
        "Counts the block's GPU clock cycles, from the issue of its first row to the issue of its last, "
        "into the 32-bit variable t. The body never names t. One ALU row counts 0. It raises the last "
        "row's stall to at least 2, a pinned one too, and the warnings say so.",
        "__sass__(inout(x), in(b), cycles(t)) { FFMA $x, $x, $b, $b }"),
    "print_cycles": (
        "print_cycles(\"text\")",
        "Prints text and the block's cycle count with printf right after the block, in every thread that "
        "runs it. The text is printable ASCII of at most 120 characters, with no quotes or backslashes.",
        "__sass__(inout(x), in(b), print_cycles(\"fma\")) { FFMA $x, $x, $b, $b }"),
}

PRESETS: Dict[str, Tuple[str, str]] = {
    "nvidia_mimicry": (
        "The default. Each row gets the spacing NVIDIA's compiler would give it, raised wherever measured "
        "limits of the GPU need more. It only ever raises a stall.",
        "__sass__(sched(nvidia_mimicry), inout(x)) { FADD $x, $x, $x }"),
    "conservative": (
        "Never spaces two dependent rows closer than NVIDIA's compiler was ever seen to space that pair. A "
        "pair it never saw waits for the full result latency.",
        "__sass__(sched(conservative), inout(x)) { FADD $x, $x, $x }"),
    "conservative_edits": (
        "The mixed mode. It schedules exactly as conservative. On a kernel still word for word as NVIDIA's "
        "compiler wrote it, the check sets aside the findings on the compiler's own spacing, and a refused "
        "fill says for each finding whether it is yours or the compiler's.",
        "__sass__(sched(conservative_edits), inout(x)) { FADD $x, $x, $x }"),
    "exact": (
        "Copies the spacing NVIDIA's compiler would emit, with no floor check, so a new hand-written pair "
        "can stall too little. The build is marked unverified when a check finds such a pair. Blocks with "
        "raw .word rows need it. Not offered on sm_80 and sm_89.",
        "__sass__(sched(exact), inout(x)) { FADD $x, $x, $x }"),
    "hardware": (
        "Fills like nvidia_mimicry, then lowers each filled row's stall to the spacing the GPU was measured "
        "to need, where that is lower than NVIDIA's. Faster, but below NVIDIA's own spacing, so the build "
        "is marked aggressive and unverified. Only a block can ask for it, and only on the arches with "
        "those measurements.",
        "__sass__(sched(hardware), inout(x)) { FADD $x, $x, $x }"),
    "nvidia_mimicry+rows": (
        "Like nvidia_mimicry, except a short list of measured row pairs runs at the spacing the GPU was "
        "seen to need, below NVIDIA's own. The build is marked aggressive and unverified. Only a block can "
        "ask for it.",
        "__sass__(sched(nvidia_mimicry+rows), inout(x)) { FADD $x, $x, $x }"),
}

OPERANDS: Dict[str, Tuple[str, str, str]] = {
    "$name": (
        "$x",
        "The register that holds binder x, written bare only where the operand is exactly x's width: a "
        "64-bit binder in DADD, a 32-bit one in FADD. Any other fit refuses and names the part to write.",
        "FADD $r, $a, $b"),
    "$name.unit": (
        "$x.0 … $x.7 · $x.x $x.y $x.z $x.w",
        "One 32-bit part of a wide binder, and nothing wider: $v.z never means a 64-bit half. .x to .w are "
        "the same as .0 to .3.",
        "FADD $s, $v.x, $v.y"),
    "$name.d": (
        "$x.d0 … $x.d3 · $x.dx … $x.dw · $w.q0 · $w.q1",
        "A 64-bit part of a 128-bit or 256-bit binder (.dx to .dw are the same as .d0 to .d3), or a 128-bit "
        "part of a 256-bit binder. They are lowercase, unlike the scratch groups D0 and Q0.",
        "DADD $r, $v.d0, $v.d1"),
    "$name.64": (
        "$p.64 · [$p.64+0x8]",
        "A 64-bit binder written as an address, the way nvdisasm prints a register pair in brackets. An "
        "offset follows as in any SASS address.",
        "LDG.E $r, desc[AUTO][$p.64+0x10]"),
    "$name.lo": (
        "$x.lo · $x.hi",
        "The bottom and top halves of the binder's width: 32 bits each of a 64-bit binder, 64 of a 128-bit "
        "one, 128 of a 256-bit one.",
        "STG.E.128 desc[AUTO][$p.64], $w.hi"),
    "$name[i]": (
        "$v[0] · $v[0x7] · $v[2].y · $v.q1 · !v[3]",
        "Element i of an array binder, exactly as wide as the element, with a wide element's parts after it. "
        "i is a decimal or hex literal, never a macro, because the block's rows never pass through the C "
        "preprocessor. An index past the end refuses (array_index). $v.q<k> and $v.d<k> name the 128-bit "
        "and 64-bit groups of an _x128 array.",
        "FMUL $v[3], $v[3], $k"),
    "!name": (
        "!x · !x.0 · !$x",
        "The same register as $x, plus your claim that this is its last use, so the tool may reuse it as "
        "scratch right after. The tool checks the claim and refuses if x is still needed. An in binder "
        "that is dead after the block is released after its last use without !.",
        "FADD $r, !a, $b"),
    ".reuse": (
        "$x.reuse · R4.reuse · $x.r · R4.r",
        "The operand reuse flag, as nvdisasm prints it: the next read of the same register in the same slot "
        "may take the value from the operand cache. A write of the register in between does not refresh that "
        "copy, so the build clears every flag whose register is written before the cache drops it (at a "
        "yield-0 row or a BRA), or whose cache entry reaches a call, return, warp sync or exit first, and its "
        "reply names each one it cleared (#5908). .r is a shorter spelling of the same flag: a row may write "
        "either, and the tools always print .reuse.",
        "FFMA $r, $a.reuse, $b, $c"),
    "desc[AUTO]": (
        "desc[AUTO][$p.64]",
        "The function's global-memory descriptor, for a load, store or atomic. The tool reuses the one the "
        "function already loaded, or loads its own copy. On sm_80 and sm_89 the descriptor is never "
        "printed, so a row may be written plain or with desc[AUTO].",
        "STG.E desc[AUTO][$p.64], $r"),
    "physical": (
        "R42 · UR9 · P3 · UP2 · RZ · URZ · PT · UPT",
        "A physical register or predicate, used as written. The build takes one only when nothing live "
        "uses it; a register above the kernel's count raises the count. RZ, URZ, PT and UPT read as zero "
        "or true, as in any SASS.",
        "MOV R42, $a"),
    "immediate": (
        "0x10 · -4 · 1.5 · 1e-3 · inf",
        "A constant operand. Any spelling of the same value works, a float is rounded to the operand's "
        "width, and a value that does not fit refuses with the spelling to write.",
        "FFMA $r, $a, 0.5, $b"),
    "label:": (
        "name:",
        "A branch target inside the block: a lowercase-initial name ending in a colon, on a row of its "
        "own. A label on the last row names the block's end.",
        "loop:"),
    "@guard": (
        "@P0 · @!VP1 · @UP2",
        "A guard: the row runs only in the lanes where the predicate is true (or false, with !).",
        "@VP0 BRA loop"),
}

REGS: Dict[str, str] = {
    "V": "A scratch R register, any number.",
    "E": "A scratch R register with an even number.",
    "O": "A scratch R register with an odd number.",
    "D": "A scratch pair of R registers on an even base. Bare only in a 64-bit operand; D0.x and D0.y are its 32-bit parts.",
    "Q": "A scratch quad of R registers on a base divisible by 4. Bare only in a 128-bit operand; Q0.x to Q0.w are its 32-bit parts and Q0.d0 and Q0.d1 its 64-bit parts.",
    "X": "A scratch octet of 8 R registers on a base divisible by 8. X0.0 to X0.7 are its 32-bit parts, X0.d0 to X0.d3 its 64-bit parts, and X0.q0 and X0.q1 its 128-bit parts.",
    "UV": "A scratch uniform register (UR): one 32-bit value the whole warp shares.",
    "UD": "A scratch pair of uniform registers on an even base.",
    "UQ": "A scratch quad of uniform registers on a base divisible by 4.",
    "UX": "A scratch octet of uniform registers on a base divisible by 8.",
    "VP": "A scratch predicate, one of P0 to P6. It works as a guard too: @VP0.",
    "UVP": "A scratch uniform predicate, one of UP0 to UP6.",
}

REG_EXAMPLES: Dict[str, str] = {
    "V": "FMUL V0, $a, $a",
    "E": "IADD3 E0, $n, 0x1, RZ",
    "O": "IADD3 O0, $n, 0x1, RZ",
    "D": "LDG.E.64 D0, desc[AUTO][$p.64]",
    "Q": "LDG.E.128 Q0, desc[AUTO][$p.64]",
    "X": "IADD3 $r, X0.5, X0.7, RZ",
    "UV": "UMOV UV0, 0x10",
    "UD": "UMOV UD0.y, 0x0",
    "UQ": "R2UR UQ0.y, $a",
    "UX": "UTMALDG.4D [UX0], [UD0]",
    "VP": "ISETP.GT.AND VP0, PT, $a, RZ, PT",
    "UVP": "UISETP.NE.AND UVP0, UPT, UV0, URZ, UPT",
}

SPAN: Dict[str, Tuple[str, str, str]] = {
    "S": ("S<0-15> · S-",
          "Stall: the cycles before this warp may issue its next row. Every span needs one. Stall 0 is "
          "legal only on NOP, and stalls 0 and 12 to 15 need Y. A span with only S and Y pins those two, and "
          "the scheduler sets W, R and B (in a block with a raw word they mean none). S- is the mirror: the "
          "span pins W, R and B, and the scheduler sets the stall and yield (not in a block with a raw word).",
          "{S4} FFMA $x, $x, $b, $b"),
    "Y": ("Y",
          "Yield: the scheduler may switch to another warp after this row. Without Y the warp keeps "
          "issuing.",
          "{S12 Y} NOP"),
    "W": ("W<0-5> · W-",
          "Write scoreboard: the scoreboard this row's result releases when it is written, for a load or "
          "another variable-latency row. W- means none, the default once the span writes R or B.",
          "{S1 W0} LDG.E $r, desc[AUTO][$p.64]"),
    "R": ("R<0-5> · R-",
          "Read scoreboard: the scoreboard this row releases once it has read its source registers, so a "
          "later row may overwrite them. R- means none, the default once the span writes W or B.",
          "{S1 R1} STG.E desc[AUTO][$p.64], $r"),
    "B": ("B<0,1,…> · B-",
          "Wait mask: the scoreboards that must be released before this row issues, a comma list of 0 to "
          "5. B- means none, the default once the span writes W or R.",
          "{S1 B0} FADD $r, $r, $a"),
}

DIRECTIVES: Dict[str, Tuple[str, str, str]] = {
    ".mark": (".mark name · .mark \"name\"",
              "A Warp timeline mark just before the next SASS row. It emits no SASS. A name is an "
              "identifier or a quoted string of at most 80 characters.",
              ".mark after_fma"),
    ".begin": (".begin name",
               "Opens a named bracket that a Warp timeline capture times as one span, up to the .end of the "
               "same name. Brackets nest, hold at least one row and close inside their block.",
               ".begin fma"),
    ".end": (".end name",
             "Closes the bracket that the .begin of the same name opened in this block.",
             ".end fma"),
    ".word": (".word 0x<32 hex digits> · .word lo, hi",
              "A raw 128-bit instruction word, shipped exactly as written, with its own control bits and "
              "guard. The block needs arch(...) and sched(exact), and every text row in it needs a span.",
              ".word 0x000fca00000000000000002828297221"),
    "conditional": ("#if cond · #ifdef NAME · #ifndef NAME · #elif cond · #else · #endif",
                    "Chooses which rows the block assembles, as the compiler's preprocessor decides for this "
                    "kernel's build. Each directive is alone on its line, and a conditional opens and closes inside "
                    "the block. A dropped row is never assembled, but a raw .word asks for arch(...) and sched(exact) "
                    "in any branch, and any other directive, such as #define, refuses in any branch. A "
                    "[sass_defines] name in a condition refuses, because the preprocessor never sees one.",
                    "#if __CUDA_ARCH__ >= 1200"),
}

# Allowed control-flow rows, and the barrier forms a block may hold. The refused roots come from
# syntax.CONTROL_FLOW_OPCODES with syntax.control_flow_refusal's own reasons.
FLOW_ALLOWED: Dict[str, Tuple[str, str]] = {
    "BRA": ("A branch to a label of the same block. It may carry a guard and one predicate operand, as nvcc "
            "writes them.", "@VP0 BRA loop"),
    "BRA.U": ("A uniform branch to a label of the same block, with an optional uniform predicate operand.",
              "BRA.U !UVP0, done"),
    "BRA.U.ANY": ("A branch taken when the predicate holds in any lane, to a label of the same block.",
                  "BRA.U.ANY UVP0, loop"),
    "BRA.DIV": ("A branch taken while the warp is diverged, to a label of the same block, with a uniform "
                "mask register. Both of its paths must compute the right answer.", "BRA.DIV UV0, slow"),
    "EXIT": ("Ends the thread, not just the block. On an exiting path nothing after the block runs, so the "
             "write-back of out(x = lvalue) and later stores are skipped. Plain EXIT only, with an optional "
             "guard and predicate operand.", "@VP0 EXIT"),
    "BAR.SYNC": ("A block-wide barrier with one constant id from 0 to 15 and no predicate, at its written "
                 "position. Every thread of the block must reach it.", "{S1 B-} BAR.SYNC 0x0"),
    "BAR.SYNC.DEFER_BLOCKING": ("The same barrier in its deferred-blocking form, as __syncthreads() "
                                "compiles on newer arches.", "{S1 B-} BAR.SYNC.DEFER_BLOCKING 0x0"),
}

# Why each refused control-flow root stays in CUDA, by the reason syntax.control_flow_refusal groups it under
# (syntax._CONTROL_FLOW_WHY's keys); the roots themselves come from syntax.CONTROL_FLOW_OPCODES.
FLOW_REFUSED: Dict[str, str] = {
    "RET": "A block has no call frame to return from. A return in CUDA stays in CUDA.",
    "CALL": "A call needs a callee and the calling convention, which a block does not have.",
    "BRX": "An indirect jump has no target the block can check.",
    "JMP": "An indirect or absolute jump has no label the block can check.",
    "BSSY": "Convergence barriers pair with rows outside the block, and the compiler owns the warp's "
            "reconvergence.",
    "KILL": "KILL ends a thread without EXIT's bookkeeping.",
    "BPT": "A breakpoint or trap stops the kernel.",
    "PRE_VOLTA": "A control transfer of older GPUs that no arch here has.",
    "BRA.INC": "A counting branch that no compiled kernel uses, so nothing models what it counts.",
    "BRA.CONV": "A block models only BRA.DIV's form of this branch. Write BRA.DIV, or keep it in CUDA.",
    "EXIT": "An EXIT with a modifier changes what exiting does. Write plain EXIT.",
    "BRA": "A branch form the block does not model.",
}

STAGES: Dict[str, str] = {
    "syntax": "The block's text: a binder, an option, a row, a span, a label or a directive could not be read.",
    "compile": "The CUDA source around the blocks did not compile.",
    "match": "The tool could not find each block's placeholder code in the compiled kernel, or the kernel "
             "has a shape it cannot patch safely.",
    "bind": "A row's registers: a binder, scratch register or physical register could not be given a "
            "register the block owns.",
    "patch": "The rows could not be written into the kernel, or a check after writing them failed.",
    "sched": "The rows could not be scheduled safely: a stall or scoreboard wait the rows need cannot be "
             "met.",
    "oracle": "The bytes the patch wrote do not disassemble to the rows you wrote.",
    "accept": "The output check of the patched kernel could not finish: it was set up wrong, or the "
              "patched kernel failed to run, such as a fault. A wrong value is a result, not a refusal.",
    "unavailable": "A tool the build needs is missing on this server, such as the assembler, the scheduler "
                   "data or the disassembler.",
    "ref": "The reference build: a block has no else body, or the else body cannot build.",
    "arch": "The build's arch does not take inline SASS.",
}

# ---------------------------------------------------------------- refusal codes
# code -> (the stage it usually refuses at, what it means, how to fix it). A code's stage can differ by
# where it is raised, so the stage is a guide, not a promise. tests/test_sassref_coverage.py holds the keys
# to the codes the engine raises.
_S, _C, _M, _B, _P, _K, _O, _U, _R = ("syntax", "compile", "match", "bind", "patch", "sched", "oracle",
                                      "unavailable", "ref")
_REPORT = "This is a fault in the tool, not in your block. Report the kernel."
_REBUILD = "Build again. If it refuses again, simplify the code around the block or report the kernel."
def _arch_lists() -> Tuple[List[str], List[str]]:
    """The arches inline SASS builds for, newest first: (full, hidden-descriptor), from the fleet and the
    engine's own arch check."""
    from rsi_core.arches import ALL_ARCHS
    from .errors import MIN_SM, arch_supported
    ok = [a for a in reversed(ALL_ARCHS) if arch_supported(a)[0]]
    sm = lambda a: int("".join(c for c in a if c.isdigit()))  # noqa: E731
    return [a for a in ok if sm(a) >= MIN_SM], [a for a in ok if sm(a) < MIN_SM]


_FULL_ARCHS, _DESC_ARCHS = _arch_lists()
_ARCHS = _FULL_ARCHS + _DESC_ARCHS

REFUSALS: Dict[str, Tuple[str, str, str]] = {
    "look_trace_live_headers": (_S, "A header changed while the saved source's trace was compiling.",
                                "Build the source with the current headers, then trace that build."),
    # ---- the block's text, before anything compiles
    "syntax": (_S, "The block's text cannot be read: a binder, an option, a row, cycles(...) or a raw word "
                   "is malformed, or the file holds no __sass__ block.",
               "The message names the token and the shape to write instead."),
    "span": (_S, "A control span is malformed: an unknown or repeated field, a value out of range, a span with "
                 "no S, stall 0 or 12 to 15 without Y, or a span on a raw word.",
             "Write {S<0-15> [Y] W<0-5|-> R<0-5|-> B<0-5,...|->}, add Y where the message says, and drop spans "
             "from .word rows."),
    "sched_mode": (_S, "A preset the build cannot use: an unknown name, two blocks that end up with "
                       "different presets (a block without sched(...) takes the request's), or a preset with "
                       "no data for this arch (exact on sm_80 and sm_89, hardware outside its arches).",
                   "Use one of the presets the message lists, and give every block the same sched(...), or "
                   "split the blocks into separate kernels."),
    "control_flow": (_S, "Control flow a block cannot hold: a return, call, indirect jump or convergence "
                         "barrier, a branch or EXIT with a bad operand, a row no path reaches, a loop with no "
                         "way out, or a loop that a jump enters past its first row.",
                     "Keep calls and returns in CUDA, branch only to a label of this block, and label a row that "
                     "follows an unconditional BRA or EXIT."),
    "label": (_S, "A label problem: one defined twice, a branch to a label the block does not have, or a name "
                  "that is not a lowercase-initial identifier.",
              "Define each label once, in the block that branches to it."),
    "barrier": (_S, "A barrier form a block cannot hold.",
                "Use BAR.SYNC or BAR.SYNC.DEFER_BLOCKING with one constant id from 0 to 15 and no predicate."),
    "membar": (_S, "A memory barrier row in a block. ptxas often writes four `@!PT LDS RZ, [RZ]` rows in front "
                   "of a MEMBAR, and a block's own MEMBAR would ship without them.",
               "Use the fence option instead: __sass__(fence, ...)."),
    "cs2r_laneid": (_S, "CS2R of SR_LANEID reads 0 in every lane.",
                    "Read the lane with S2R, as in S2R V0, SR_LANEID."),
    "empty_body": (_S, "The block has no instruction row, or the preprocessor dropped every row of it.",
                   "Write at least one instruction. If the preprocessor dropped the rows, keep an instruction outside "
                   "the conditional, or put the #if around the whole block."),
    "bracket": (_S, "A .begin or .end is malformed: no name, a name used twice, a bracket left open, crossed "
                    "or empty, or a span on it.",
                "Close each .begin with the .end of the same name, nested, around at least one row."),
    "mark_scope": (_S, "A __mark__ is not a statement of its own on its own line, or sits in a block body.",
                   "Put __mark__(\"name\"); on its own line before a statement, in braces. Inside a block "
                   "write .mark."),
    "scratch_unit_access": (_S, "A part a scratch register does not have: any on a one-register class (V0.x), "
                                "or past the group's size (D0.z, Q0.4, D0.d0).",
                            "Drop the suffix, or use a group class and an in-range member."),
    "raw_block_row_unpinned": (_S, "A text row in a block with raw words has no span.",
                               "Give every text row of the block a span, such as {S1 W- R- B-}."),
    "raw_word_control": (_S, "A raw word's control bits break an encoding rule: stall 0 or 12 to 15 without "
                             "yield, or scoreboard 6.",
                         "Fix the control bits the message names."),
    "raw_arch_missing": (_S, "A block with raw words does not say which arch they are for.",
                         "Add arch(...), as in __sass__(arch(sm_120a), ...)."),
    "raw_arch_mismatch": (_S, "The raw words are written for one arch, and this build is for another.",
                          "Build for the arch the words name, or rewrite the words for this arch."),
    "raw_needs_exact": (_S, "A block with raw words, in a build whose preset checks floors.",
                        "Add sched(exact) to every block of the build."),
    "raw_sb_scope": (_S, "A block with raw words, scheduled with a scope that may change the words.",
                     "Build with the default block scope."),
    "internal": (_S, "The source rewrite would have moved a line.", _REPORT),
    # ---- the arch and the compile
    "arch_unsupported": ("arch", "The build's arch does not take inline SASS: it is older than sm_80, or not "
                                 "one the tool has data for.",
                         "Build for " + ", ".join(_ARCHS[:-1]) + " or " + _ARCHS[-1] + "."),
    "compile": (_C, "The CUDA source did not compile, or it is a debug (-G) build. A binder whose size "
                    "does not fit its width suffix, or is not 4, 8, 16 or 32 bytes, stops the compile with a "
                    "message naming the binder.",
                "Fix the CUDA error the message quotes, or build without debug code generation."),
    "trace_flags_not_safe": (_C, "A traced build was asked for with a compile flag a trace cannot take.",
                             "Trace with the kernel's ordinary build settings."),
    "marker_scan_unavailable": (_C, "A traced build could not check the exact text it compiles.",
                                "Trace with the kernel's ordinary build settings."),
    "headers_unchecked": (_C, "A block trace's compile left no preprocessed text that names the traced "
                              "file, so which headers it read is unknown and a header that is not UTF-8 "
                              "could not be refused; nothing it built is used.",
                          "Trace with the kernel's ordinary build settings."),
    "marker_twin_not_runnable": (_C, "The kernel would run with its blocks' placeholder code still in it, which "
                                     "cannot run on a GPU.",
                                 "Build the kernel so its blocks are patched, then run, time or trace that build. "
                                 "A compare of a patched build compares against ref: \"ref\", the pinned "
                                 "else-body twin."),
    "preprocess_failed": (_C, "A trace could not preprocess the source with this set of defines.",
                          "Fix the error the message quotes, then trace again."),
    # ---- finding the blocks in the compiled kernel
    "match": (_M, "The blocks' records do not fit this build, or the compiled kernel cannot be read.", _REBUILD),
    "line_untranslatable": (_M, "A block's source line has no place in the compiled kernel's line table.",
                            _REBUILD),
    "cubin_sha_mismatch": (_M, "The blocks' records belong to a different compiled kernel.", _REBUILD),
    "function_not_found": (_M, "A function named for the build is not in the compiled kernel.",
                           "Name one of the functions the message lists."),
    # matcher.py's two refusals and their hint read these words. A rebuild gives the same code.
    "unresolvable_base": (_M, "A row at a placeholder offset, or at a shared address the tool cannot compute, "
                              "may be a block's placeholder code or the kernel's own access, and the tool "
                              "cannot tell which, so it cannot prove the block matched or was compiled out.",
                          "If the named row is the kernel's own access, index that array from another "
                          "constant offset or align the pointer; if it is in a kernel with no block, pass "
                          "functions to skip that kernel; otherwise report the kernel."),
    # matcher.py's refusal and its reply's hint read these words. Rebuilding cannot help, and
    # neither can unrolling, because a grid-stride loop's trip count is unknown. The matcher sees only the
    # register, not the loop, so the words say what it knows. Since the reported case it proves a register 0 where ptxas
    # sets it to 0 on every path to the row and no row between may write it, and only a register it cannot
    # prove 0 refuses.
    "marker_base_not_uniform": (_M, "The named row has a placeholder offset on an ordinary register that the "
                                    "tool cannot prove holds 0 there. Either the compiler holds a block's "
                                    "placeholder address in it, as it may for a block in a loop it keeps, or "
                                    "the row is the kernel's own access at that offset, and the tool cannot "
                                    "tell which.",
                                "Move the block out of the loop, or put the whole loop inside the block."),
    # docs/PLAN_DEFINES.md §4: a plan's defines, read as #NAME (inline_sass/sass_defines.py)
    "sass_define_unknown": (_B, "A row reads #NAME, and neither the kernel's plan nor the build gives such a "
                                "define, or no plan gives the kernel any. Each kernel of a __sass__ block in a "
                                "shared function reads its own plan's values.",
                            "Set NAME under [sass_defines] in that kernel's plan (on the command line, the "
                            "plan --plan-file gives), or under [defines] if C++ reads it too. A bare NAME is "
                            "never a define, so write #NAME."),
    "sass_define_not_number": (_B, "A row reads #NAME, and NAME is a C++ define whose value C++ and the "
                                   "assembler would not read as the same number, such as float, 010 (octal 8 "
                                   "in C++) or 2UL.",
                               "Give it a plain value, such as 4, -4, 0x10 or 1.5, or put a SASS-only value "
                               "under [sass_defines]."),
    "sass_define_position": (_B, "A #NAME stands where one immediate does not: glued to other text, inside a "
                                 "control span or a quoted string, in a directive row such as .word or .mark, "
                                 "as an operand of a branch, barrier, wait, vote or other opcode the scheduler "
                                 "analyses itself, or where the value would change how the row parses.",
                             "Use #NAME only where an immediate goes, after a space, a comma, [ or + and "
                             "before a space, a comma, ] or +, such as IADD3 $j, $i, #STRIDE, RZ or "
                             "[$p.64+#OFF]."),
    "array_index": (_B, "A row names an array element or group past the array's end, such as $v[8] of an "
                        "8-element array or $v.q2 of an 8-float _x128 array.",
                    "Use an index the message names: the elements run from $v[0] to the length less one."),
    "width_mismatch": (_M,"A binder or part is not exactly as wide as the operand it sits in, such as a 64-bit "
                           "$a in FMUL or $v.z in DADD. Or a binder's size in the compiled kernel differs from "
                           "its width suffix, or a part such as $x.3 is past its width. A suffix "
                           "that does not fit the variable's type, such as in_64 on a float, stops the compile "
                           "instead.",
                       "Correct the width suffix or the variable's type, pack small values into a 32-bit "
                       "variable, and name units inside the binder's width."),
    "cfg_unresolved": (_M, "An indirect branch near the block has no proven targets.",
                       "Keep the block away from the switch or computed jump, or move that code out of the "
                       "function."),
    "request": (_M, "A build setting has a value it cannot take.", "Use one of the values the message lists."),
    "refused_function_shape": (_M, "The function holds calls, returns, jump tables or convergence barriers the "
                                   "edit cannot follow.",
                               "Change the code the listed rows come from, or keep the block out of their reach."),
    "multi_entry_region": (_M, "The compiler gave a block's code a second way in: a branch from outside lands "
                               "in it, or it copied the block's first pass.",
                           "Move the block after the branch, under a plain if, or restructure the code around it."),
    "foreign_row_in_region": (_M, "The compiler put its own work inside the block's placeholder code.",
                              "Simplify the code around the block, bind the value it carries as out or inout, or "
                              "add the fence option."),
    "marker_outside_region": (_M, "The compiler moved or rotated part of a block's placeholder code.",
                              "Move the block after the branch, under a plain if."),
    "partial_instance": (_M, "Part of a block's placeholder code is missing in one copy of the block, or is there twice.",
                         _REBUILD),
    "two_blocks_one_loop": (_M, "The compiler merged two blocks into one loop.",
                            "Separate the blocks with a data dependence between them."),
    "instance_count_mismatch": (_M, "The copies of a block disagree on how many there are.",
                                "Use every binder in the block, so the compiler keeps all of it."),
    "guarded_marker": (_M, "The compiler turned the block into conditional code, or the tool could not follow "
                           "the lane guard's definition to a placeholder load, such as across a call whose "
                           "callee it cannot clear or whose return it cannot prove.",
                       "Move the block out of the condition. For a call, take the route the message names: move "
                       "a call whose return is proven below the block, or inline the function it calls."),
    "lane_guard": (_M, "A block's placeholder code lost a guard it needs.", _REBUILD),
    "lineinfo_mismatch": (_M, "The compiled kernel has no line information, or it disagrees with the blocks.",
                          _REBUILD),
    "live_out_def_in_region": (_M, "The compiler left a value inside the block's code that is used after it, "
                                   "and no binder carries it.",
                               "Bind that value as out or inout, or restructure the code around the block."),
    "live_hoisted_scaffold": (_M, "The compiler hoisted part of the block's code above it, and it is still used "
                                  "after the block.", _REBUILD),
    "liveness_opaque": (_M, "An instruction after the block has no read and write rule, so the tool cannot "
                            "prove which registers are free.",
                        "Move the block, or change the code the named instruction comes from."),
    "call_unsummarised": (_M, "A call after the block reaches code the tool cannot summarise.",
                          "Move the block, or keep the call out of the function."),
    "liveness_structural": (_M, "The register analysis broke one of its own checks.", _REPORT),
    "cfg_call_edges": (_M, "The control-flow graph cannot add the edge of a call.", _REPORT),
    "regcount_unknown": (_M, "The function's register count could not be read.", _REPORT),
    "region_bounds": (_M, "An internal check on the block's rows failed.", _REPORT),
    "bad_unit": (_M, "An internal check on a register name failed.", _REPORT),
    "inline_sass_hidden_desc": (_M, "On sm_80 or sm_89 the tool needs each row's instruction word to find the "
                                    "memory descriptor, and this match has none.", _REBUILD),
    "rw_tiers": (_U, "The table of instruction read and write rules did not load.",
                 "The server's tool data is incomplete. Tell the server's operator."),
    # ---- registers, ownership and descriptors
    "bind": (_B, "A block in the compiled kernel is not in the blocks' records.", _REBUILD),
    "arch_mismatch": (_B, "The arch differs from the one the block was found with.", _REBUILD),
    "assemble": (_B, "A row does not assemble. Often a source operand is left out, which the assembler would "
                     "fill with RZ or PT, or an immediate does not fit.",
                 "Write the row as the disassembler prints it, every source operand included, or use the "
                 "spelling the message suggests."),
    "binder_unbound": (_B, "A binder has no register in one copy of the block.", _REBUILD),
    "write_to_in": (_B, "A row writes an in binder, which is read-only.",
                    "Bind it as inout, or write a scratch register."),
    "write_to_rz": (_B, "A row writes RZ, so its result is thrown away.", "Write a binder or a scratch register."),
    "missing_out_write": (_B, "An out binder is not written on every path to the block's end, or only under a "
                              "guard.", "Write it unguarded before the paths split, or on every path."),
    "read_before_write": (_B, "A row reads an out binder before the block writes it.",
                          "Read it after the first write, or bind it as inout."),
    "use_after_release": (_B, "A row reads a register after ! said its last use was earlier.",
                          "Move the ! to the real last use, or drop it."),
    "release_aliased": (_B, "! releases a register another binder shares.", "Drop the !."),
    "release_class": (_B, "! on a register class that cannot be released, such as a predicate.", "Drop the !."),
    "release_live_out": (_B, "! releases a variable the code after the block still reads.",
                         "Drop the !, or stop using the variable after the block."),
    "raw_register_not_free": (_B, "A physical register a row names is in use where the block runs.",
                              "Use a scratch register (V0, UV0, VP0) instead, or a register the message says is "
                              "free."),
    "read_illegal": (_B, "A row reads a register the block does not own, often the hidden half of a wide "
                         "operand.", "Read a binder or a scratch register, of the operand's full width."),
    "write_illegal": (_B, "A row writes a register the block does not own.",
                      "Write a binder or a scratch register."),
    "proxy_fence_half": (_B, "A FENCE.VIEW.ASYNC row is only the second half of fence.proxy.async, and a block "
                             "cannot write the MEMBAR.ALL.CTA before it.",
                         "Write the fence in CUDA after the block, with the block's fence option on."),
    "scratch_read_before_write": (_B, "A scratch register is read before it is written on some path.",
                                  "Write it first, before the branch splits the paths, or on every path."),
    "prefix_copy_cycle": (_B, "The copies that move inout values into place would overwrite each other.",
                          "Use distinct variables for the inout binders."),
    "prefix_copy_clobbers": (_B, "Moving an inout value into place would overwrite a register another binder "
                                 "shares.", "Use distinct variables for the binders."),
    "prefix_copy_class": (_B, "An inout value would move between register files.", _REBUILD),
    "no_descriptor": (_B, "desc[AUTO] has no memory descriptor to reuse, and this arch has no known place to "
                          "load one from.",
                      "Load or store through a pointer elsewhere in the kernel, or drop desc[AUTO]."),
    "descriptor_ambiguous": (_B, "The function uses more than one memory descriptor, usually because of a cache "
                                 "hint, so desc[AUTO] cannot tell which to use.",
                             "Build the hinted load without its cache hint."),
    "descriptor_policy": (_B, "On sm_80 or sm_89 the function's descriptor carries a custom cache policy.",
                          "Keep that memory access in CUDA, outside the block."),
    "descriptor_not_dominating": (_B, "On sm_80 or sm_89 the descriptor is not loaded once before the block on "
                                      "every path.",
                                  "Move the block after the function's first global load, or keep the access "
                                  "in CUDA."),
    "computed_descriptor": (_B, "The function computes its memory descriptor in a way the tool cannot prove, "
                                "often around a printf call.",
                            "Keep that memory access in CUDA, or time the block in a kernel without printf."),
    "driver_locality_table": (_B, "On an sm_100-class GPU the block loads from c[0x0][0x40..0xbf], the locality "
                                  "table the driver owns, and the original kernel never reads it. Only a load "
                                  "whose address needs no register refuses: an immediate, or an RZ or URZ "
                                  "base.",
                              "Read the side from an sm_side fill, or build from CUDA source that reads "
                              "%locality_domain, whose CUDA 13.5 lowering is the example."),
    "hidden_desc_unread": (_B, "On sm_80 or sm_89 a memory instruction outside the block names no descriptor, so "
                               "the function's descriptor is unproven.",
                           "Keep the block's memory access in CUDA, or build for sm_90a or newer."),
    "hidden_desc_ur": (_B, "On sm_80 or sm_89 a row names or writes the hidden descriptor's registers.",
                       "Write the memory row plain or with desc[AUTO], and use scratch registers elsewhere."),
    "hidden_desc_global_op": (_B, "On sm_80 or sm_89 a memory instruction whose descriptor cannot be checked.",
                              "Keep it in CUDA, around the block."),
    "hidden_desc_encoding": (_B, "On sm_80 or sm_89 this memory instruction has no proven encoding with the "
                                 "function's descriptor.",
                             "Use the form the message suggests, such as ATOMG for a reduction."),
    "hidden_desc_spacing": (_P, "On sm_80 or sm_89 a memory instruction issues too soon after its descriptor "
                                "is written.", "Put the memory row later in the block."),
    "ldgsts_guard_removed": (_B, "no_ldgsts_guard asks for LDGSTS rows without their three guard rows.",
                             "Drop no_ldgsts_guard, or add force to the block."),
    "scratch_pool_dry": (_B, "No free register is left for a scratch name (R, P or UP); the reply has the counts and "
                             "names the routes that help.",
                         "Keep fewer R names live at once (in a loop, reuse one), write the names the reply lists in "
                         "the class it names, grow R, keep fewer VP or UVP names live at once, or move the block."),
    "reconverge": (_B, "A block that may split the warp gets bind's own BSSY before it and BSYNC after it, "
                       "but the function names all 16 convergence barriers, or a NANOSLEEP or YIELD may run after "
                       "the block's split, and on an A100 no BSYNC regrouped lanes that had slept apart.",
                   "Branch on a warp-wide predicate (UP, UVP), or keep the sleep off the paths after a branch "
                   "that splits the warp."),
    "uniform_pressure": (_B, "No aligned run of free uniform registers is left for a uniform group (UR never grows); "
                             "the reply names the routes that help.",
                         "Keep fewer uniform names live at once (in a loop, reuse one), write the names the reply "
                         "lists in the class it names, or move the block."),
    "register_file_mismatch": (_B, "A scratch register of the wrong file: an R name where the instruction takes "
                                   "a uniform register, or the reverse.",
                               "Use the class the message names: UV, UD, UQ or UX for uniform, V, D, Q or X for R."),
    "group_too_narrow": (_B, "An operand is wider than its scratch register in a text edit that names it through .vreg.",
                         "Use a group as wide as the operand: D for 64 bits, Q for 128."),
    "group_misaligned": (_B, "A wide operand in a text edit named through .vreg starts on a group member that is "
                             "not aligned to its width.",
                         "Write the part as wide as the operand (Q0.d1 for 64 bits), or use a pair."),
    "unknown_operand_width": (_B, "The tool cannot tell how many registers an operand of this row touches.",
                              "Use a physical register or a binder there, or write the row another way."),
    "vsass": (_B, "A scratch register could not be placed.", "The message names the cause."),
    "raw_word_touches_binder": (_B, "A raw word uses a binder's register.",
                                "Move the value through a text row (MOV R40, $x) and use R40 in the word."),
    "raw_footprint_unknown": (_B, "A raw word decodes to an instruction with no read and write rule.",
                              "Write it as a text row."),
    "raw_footprint_unbounded": (_B, "A raw word moves predicate bits by mask, and the block does not list the "
                                    "whole predicate bank.", "Add clobber(P0-P6) (or UP0-UP6)."),
    "raw_word_undecodable": (_B, "The disassembler reads no instruction in a raw word.",
                             "Write a word the disassembler reads."),
    "raw_pc_relative": (_B, "A raw word means something different at another address.", "Write it as a text row."),
    "raw_control_flow": (_B, "A raw word is a branch, call, barrier or fence.", "Write it as a text row."),
    # ---- writing and scheduling the rows
    "patch": (_P, "The rows could not be written into the kernel: the compiled kernel changed during the "
                  "build, or a check after writing failed.", _REBUILD),
    "call_return_at_risk": (_P, "A row the build adds could change where a call in the kernel returns to: a "
                                "branch or reconvergence the return-address check cannot follow, or a row that "
                                "touches where the call's return address is kept.",
                            "Follow the message's last sentence for a row of your own: use another register, "
                            "keep it off local memory, place it where the address is dead, or branch only "
                            "between rows that hold the address in the same places. When the row is one "
                            "of bind's reconvergence rows, take the branches that may split the warp out of "
                            "the block, so the build adds none. Moving such a block away from the call the "
                            "message names helps only in a kernel whose every call the check can follow: a "
                            "call to a label of the kernel, or printf, malloc, free or assert as the compiler "
                            "writes them in a kernel with no switch compiled to a jump table."),
    "sb_scope": (_P, "An unknown scoreboard scope.", "Use one of the scopes the message lists."),
    "line_map": (_P, "The server's tools cannot rewrite the kernel's line table.",
                 "The server's tools are out of date. Tell the server's operator."),
    "raw_word_changed": (_P, "A raw word did not ship exactly as written.", _REPORT),
    "raw_word_needs_wait": (_P, "A raw word would need wait bits it does not carry.",
                            "Add the B bits the message names to the word, or put a text row before it."),
    "raw_seam_waits": (_P, "The block's first rows would need waits that a raw word cannot take.",
                       "Put a text row before the raw word."),
    "raw_decode_disagrees": (_P, "Two decoders read a raw word differently.", _REPORT),
    "raw_word_neighbour": (_P, "A cleanup pass would have merged a row into a raw word.", _REPORT),
    "stale_reuse": (_P, "A row that ships as written (a raw word, a pinned row, or a row of another .text section "
                        "the build leaves but a call may reach) carries a .reuse flag the check must clear: the "
                        "build may write its register while the operand cache still holds it, or the cache entry "
                        "may live on past a call, a warp sync, an exit, a yield, a sleep or a waiting barrier. "
                        "Or a flag must go and clearing it would turn the row into another instruction.",
                    "Drop .reuse from the operand the message names."),
    "reuse_unnamed_bit": (_P, "A row sets an operand-reuse bit (122 to 125) that no reuse port of its form names, so "
                              "the check cannot tell a .reuse flag from an instruction field.", _REPORT),
    "reuse_check_unavailable": (_U, "The .reuse check could not load the arch's operand schema or register "
                                    "classifier, so no .reuse flag of the build could be proven safe.",
                                "The server's tools are incomplete for this arch. Tell the server's operator."),
    "raw_audit_incomplete": (_P, "The check of a raw-word build's spacing did not finish.", _REBUILD),
    "bracket_crossed": (_P, "Code of a __clk__ body ended up outside its two clock reads, or the build could not "
                            "show that it did not.",
                        "Name every value the body reads or writes after the text, or time it with a __sass__ "
                        "block's cycles(t)."),
    "sched": (_K, "The rows could not be scheduled safely: two dependent rows are pinned closer than the GPU "
                  "allows, or a scoreboard wait cannot be placed.",
              "Raise the stall the message names, or drop the spans and let the scheduler fill the rows."),
    "sched_floor": (_K, "Not a refusal of its own: the record a forced build carries for each dependent pair it "
                        "shipped closer than the scheduler's floor, NVIDIA's contract or the guard law allows, "
                        "with your spans as written. Without force the same block refuses with sched.",
                    "Raise the pinned stall, or drop the span."),
    "forced_span_changed": (_P, "A forced build ships the stall, yield and scoreboards of your spans as "
                                "written, adding only a wait a row needs, and the re-run in exact changed one "
                                "of those fields (the refusal names each row and field).",
                            "Leave that row without a span, so the scheduler places it."),
    "forced_block_scope": (_P, "A block's force covers its own pairs, and the forced re-run in exact would "
                               "also ship a pair below the scheduler's floor that it cannot tie to a forced "
                               "block: one in a block (or another kernel) whose own force is off, one with no "
                               "row in any block, one the floor audit could not map to source lines, or a row "
                               "outside the forced blocks that passes the floor only if it changes.",
                           "Add force to that block's options too, or force the whole build if every row "
                           "should ship as written."),
    "exact_without_laws": (_K, "Not a refusal of its own: the record a forced build carries when it ran in exact "
                               "on sm_80 or sm_89, where exact has no measured laws, so the rows left to the "
                               "scheduler took NVIDIA's predicted spacing unchecked. Without force, exact there "
                               "refuses with sched_mode.", "Build without force in nvidia_mimicry or conservative."),
    "oracle": (_O, "The patched bytes do not disassemble to the rows that were written.", _REPORT),
    # ---- tools and checks
    "unavailable": (_U, "A tool the build needs is missing or changed on this server, such as the assembler, "
                        "the scheduler data, the disassembler or the compiler.",
                    "Tell the server's operator; nothing in the block needs to change."),
    "accept": ("accept", "The output check of the patched kernel could not finish: it was set up wrong, or "
                         "the patched kernel failed to run, such as a fault (an illegal address).",
               "Fix the setting the message names. If the kernel faulted, check the block's addresses and "
               "the registers it writes."),
    # ---- the reference twin and the block trace
    "ref": (_R, "A block has no else body, so no reference twin can be built.",
            "Give every __sass__ block in the file an else { ... } body."),
    "ref_blocks": (_R, "The source holds __ref__ blocks, which already state its reference.",
                   "Use the reference those blocks build."),
    "no_source": (_R, "The kernel has no source to build a reference twin from.", "Build the kernel first."),
    "no_blocks": (_R, "The source has no __sass__ block, so it needs no reference twin.",
                  "Plain CUDA is its own reference."),
    "block_in_other_kernel": ("trace", "A traced block is in another kernel than the one traced.",
                              "Trace the kernel the block is in."),
    "no_points": ("trace", "The trace has nothing to record: no block, binder or __trace__ point.",
                  "Add a __trace__ point, or trace a kernel with a block."),
    "too_big": ("trace", "The trace would record more than a run can return.",
                "Trace fewer blocks or loop iterations."),
    "trace_arg": ("trace", "A __trace__ call's arguments do not parse, or one of them writes something.",
                  "Name plain values: __trace__(a, b);."),
    "trace_block": ("trace", "A block number the trace names is not in the file.",
                    "Use the block numbers the message lists, counted from 0 in source order."),
    "trace_expr": ("trace", "A binder's expression would read different memory on the two sides of the trace, "
                            "or the binder is an array, which a block trace cannot record.",
                   "Bind a plain variable, with no side effects, and an array's elements as scalars."),
    "trace_ref": ("trace", "A reference or __trace_diff__ body leaves early (return, goto, break), so its "
                           "outputs would never be recorded.", "Move the early exit out of the body."),
    "trace_scope": ("trace", "A __trace__ sits inside a reference body or a block.",
                    "Move the __trace__ out of the body."),
    "block_trace_gpu_selection": ("trace", "A block trace cannot pick the GPU this way.",
                                  "Trace on the kernel's own GPU."),
    "block_trace_unlike_inputs": ("trace", "The two sides of a block trace read different inputs, because each "
                                           "ran on another GPU whose sm_side map differs.",
                                  "Run the block trace again."),
    "block_outside_main": ("trace", "A block, __trace__ or __mark__ is in a file the project's main file "
                                    "includes, and only the main file is traced.",
                           "Move it into the main .cu file."),
    # ---- the server's records of a build
    "no_manifest": ("op", "The current build recorded no __sass__ blocks, or lost the record of them. A build "
                          "whose blocks are all compiled out answers ok instead, with nothing patched.",
                    "Build again, with a __sass__ block in the source if it has none."),
    "bad_manifest": ("op", "The record of the build's blocks cannot be read.", "Build again."),
    "unstamped_manifest": ("op", "The record of the build's blocks is from an older server.", "Build again."),
    "manifest_cubin_mismatch": ("op", "The record of the blocks belongs to another build of the kernel.",
                                "Build again."),
    "no_line_translation": ("op", "The kernel's record of its lines cannot be read.", "Build again."),
    "inline_sass_function_unpatched": ("op", "A function of the kernel still holds unpatched blocks.",
                                       "Patch every function with blocks, or run a patch that covers them."),
}


# ---------------------------------------------------------------- example kernels
# The guide's kernels, by id (webui/sassref.html places each by its id). `arches`: where a build of it is
# shown and tested; `expect`: "ok", or the refusal code a build gives.
BOTH = ("sm_120a", "sm_90a")
EXAMPLES: Dict[str, Dict[str, Any]] = {}


def _example(eid: str, title: str, source: str, *, expect: str = "ok", arches: Tuple[str, ...] = BOTH) -> None:
    EXAMPLES[eid] = {"id": eid, "title": title, "arches": list(arches), "expect": expect,
                     "source": source.lstrip("\n")}


_example("first", "in, out and one row", """
extern "C" __global__ void scale(const float* x, float* y, float s) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), in(s), out(r)) {
        FMUL $r, $a, $s
    }
    y[i] = r;
}
""")
_example("binders", "inout with an lvalue, a width suffix and a declared input", """
extern "C" __global__ void binders(float* sum, const float2* pairs, int n) {
    int i = threadIdx.x;
    float2 v = pairs[i];
    __sass__(inout(acc = sum[i]), in_2x32(v), in_32(k = n * 2)) {
        FADD $acc, $acc, $v.x
        FADD $acc, $acc, $v.y
        I2FP.F32.S32 V0, $k
        FADD $acc, $acc, V0
    }
}
""")
_example("array", "an array bound with its count first", """
extern "C" __global__ void rows4(const float4* src, float4* dst) {
    int i = 4 * threadIdx.x;
    const float4* p = src + i;
    float4 c[4];
    __sass__(in_64(p), out_128_array(4, c)) {
        LDG.E.128 $c[0], desc[AUTO][$p.64]
        LDG.E.128 $c[1], desc[AUTO][$p.64+0x10]
        LDG.E.128 $c[2], desc[AUTO][$p.64+0x20]
        LDG.E.128 $c[3], desc[AUTO][$p.64+0x30]
    }
    for (int k = 0; k < 4; k++) dst[i + k] = c[k];
}
""")
_example("operands", "units, a last use, a reuse flag and a store", """
extern "C" __global__ void operands(const float4* v, float* out) {
    int i = threadIdx.x;
    float4 q = v[i];
    float* p = out + i;
    __sass__(in(q), in_64(p)) {
        FADD V0, $q.x, $q.y
        FFMA V0, !q.z, $q.w.reuse, V0
        STG.E desc[AUTO][$p.64], V0
    }
}
""")
_example("registers", "a quad loaded whole, read by member", """
extern "C" __global__ void scratch(const float4* src, float* out) {
    int i = threadIdx.x;
    const float4* p = src + i;
    float r;
    __sass__(in_64(p), out(r)) {
        LDG.E.128 Q0, desc[AUTO][$p.64]
        FADD V0, Q0.x, Q0.y
        FADD V1, Q0.z, Q0.w
        FADD $r, V0, V1
    }
    out[i] = r;
}
""")
_example("uniform", "a uniform register and a predicate guard", """
extern "C" __global__ void uniform(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), out(r)) {
        UMOV UV0, 0x3f800000
        FADD $r, $a, UV0
        ISETP.GT.AND VP0, PT, $a, RZ, PT
        @VP0 FADD $r, $r, $r
    }
    y[i] = r;
}
""")
_example("spans", "one row the scheduler fills and two pinned rows", """
extern "C" __global__ void spans(float* x, const float* b) {
    int i = threadIdx.x;
    float v = x[i], c = b[i];
    __sass__(inout(v), in(c)) {
        FFMA $v, $v, $c, $c
        {S4 Y} FFMA $v, $v, $c, $c
        FADD $v, $v, $c {S5 W- R- B-}
    }
    x[i] = v;
}
""")
_example("options", "a preset and a fence", """
extern "C" __global__ void options(float* x, const float* b) {
    int i = threadIdx.x;
    float v = x[i], c = b[i];
    __sass__(sched(conservative), fence, inout(v), in(c)) {
        FFMA $v, $v, $c, $c
        FFMA $v, $v, $c, $c
    }
    x[i] = v;
}
""")
_example("labels", "a counted loop with a label at the block's end", """
extern "C" __global__ void labels(const int* n, int* out) {
    int k = n[threadIdx.x], c;
    __sass__(in(k), out(c)) {
        MOV $c, RZ
        ISETP.LE.AND VP0, PT, $k, RZ, PT
        @VP0 BRA done
    loop:
        IADD3 $c, $c, 0x1, RZ
        ISETP.LT.AND VP0, PT, $c, $k, PT
        @VP0 BRA loop
    done:
    }
    out[threadIdx.x] = c;
}
""")
_example("exit", "an early EXIT", """
extern "C" __global__ void early_exit(const float* x, float* y, int n) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(i), in(n), in(a), out(r)) {
        ISETP.GE.AND VP0, PT, $i, $n, PT
        @VP0 EXIT
        FADD $r, $a, $a
    }
    y[i] = r;
}
""")
_example("marks", "a mark in CUDA, a bracket and a mark in a block", """
extern "C" __global__ void marks(const float* a, const float* b, float* out, int K) {
    float acc = 0.f;
    __mark__("loop start");
    for (int k = 0; k < K; ++k) {
        float x = a[k], y = b[k];
        __sass__(inout(acc), in(x), in(y)) {
            .begin fma
            FFMA $acc, $x, $y, $acc
            .end fma
            .mark "after fma"
            FADD $acc, $acc, $y
        }
    }
    out[threadIdx.x] = acc;
}
""")
_example("else", "an else reference and a trace point", """
extern "C" __global__ void with_else(const float* x, float* y, float s) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), in(s), out(r)) {
        FMUL $r, $a, $s
    } else {
        r = a * s;
    }
    __trace__(a, r);
    y[i] = r;
}
""")
_example("ref", "one file, two kernels", """
extern "C" __global__ void act(const float* x, float* y) {
    int i = threadIdx.x;
    float v = x[i], r;
    __ref__ {
        r = v * 0.5f * (1.0f + erff(v * 0.70710678f));
    } else {
        __sass__(in(v), out(r)) {
            FMUL $r, $v, 0.5
        }
    }
    y[i] = r;
}
""")
_example("trace_diff", "the exact and the fast exp, compared after a block", """
extern "C" __global__ void exps(const float* x, float* y) {
    int i = threadIdx.x;
    float v = x[i], r;
    __sass__(inout(v)) {
        FMUL $v, $v, 0.5
    } else {
        v = v * 0.5f;
    }
    __trace_diff__(in(v), out(r)) {
        r = expf(v);
    } else {
        r = __expf(v);
    }
    y[i] = r;
}
""")
_example("cycles", "a block that counts its own cycles", """
extern "C" __global__ void timed(float* x, const float* b, unsigned* t_out) {
    int i = threadIdx.x;
    float v = x[i], c = b[i];
    unsigned t;
    __sass__(inout(v), in(c), cycles(t)) {
        FFMA $v, $v, $c, $c
        FFMA $v, $v, $c, $c
    }
    x[i] = v;
    t_out[i] = t;
}
""")
_example("clk", "timing plain CUDA", """
extern "C" __global__ void clk(float* x, const float* b) {
    int i = threadIdx.x;
    float v = x[i], c = b[i];
    __clk__("FFMA x4", v, c) {
        v = v * c + c;
        v = v * c + c;
        v = v * c + c;
        v = v * c + c;
    }
    x[i] = v;
}
""")
_example("raw", "a raw word between two text rows", """
extern "C" __global__ void raw(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(arch(sm_120a), sched(exact), in(a), out(r)) {
        {S5 W- R- B-} MOV R40, $a
        .word 0x000fca00000000000000002828297221   // FADD R41, R40, R40
        {S5 W- R- B-} MOV $r, R41
    }
    y[i] = r;
}
""", arches=("sm_120a",))
_example("force", "a pinned stall below the floor, built anyway", """
extern "C" __global__ void forced(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(force, in(a), out(r)) {
        {S1} FADD V0, $a, $a
        {S1} FADD $r, V0, V0
    }
    y[i] = r;
}
""")
# the refusals the guide explains, each refused with the code it names
_example("bad_span", "stall 0 without Y", """
extern "C" __global__ void bad(float* x, const float* b) {
    int i = threadIdx.x;
    float v = x[i], c = b[i];
    __sass__(inout(v), in(c)) {
        {S0} FADD $v, $v, $c
    }
    x[i] = v;
}
""", expect="span")
_example("bad_floor", "two dependent rows pinned one cycle apart", """
extern "C" __global__ void bad(float* x, const float* b) {
    int i = threadIdx.x;
    float v = x[i], c = b[i];
    __sass__(inout(v), in(c)) {
        {S1} FFMA $v, $v, $c, $c
        {S1} FFMA $v, $v, $c, $c
        FADD $v, $v, $c
    }
    x[i] = v;
}
""", expect="sched")
_example("bad_scratch", "V0 read but never written", """
extern "C" __global__ void bad(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), out(r)) {
        FADD $r, $a, V0
    }
    y[i] = r;
}
""", expect="scratch_read_before_write")
_example("bad_missing_out", "an output written only under a guard", """
extern "C" __global__ void bad(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), out(r)) {
        ISETP.GT.AND VP0, PT, $a, RZ, PT
        @VP0 FADD $r, $a, $a
    }
    y[i] = r;
}
""", expect="missing_out_write")
_example("bad_write_in", "a write to an in binder", """
extern "C" __global__ void bad(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), out(r)) {
        FADD $a, $a, $a
        MOV $r, $a
    }
    y[i] = r;
}
""", expect="write_to_in")
_example("bad_release", "a read after the last use", """
extern "C" __global__ void bad(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), out(r)) {
        FADD $r, !a, $a
        FADD $r, $r, $a
    }
    y[i] = r;
}
""", expect="use_after_release")
_example("bad_align", "a 64-bit load into Q0.y", """
extern "C" __global__ void bad(const double* src, float* y) {
    int i = threadIdx.x;
    const double* p = src + i;
    float r;
    __sass__(in_64(p), out(r)) {
        LDG.E.64 Q0.y, desc[AUTO][$p.64]
        FADD $r, Q0.y, Q0.z
    }
    y[i] = r;
}
""", expect="width_mismatch")
_example("bad_file", "a uniform result in an R scratch register", """
extern "C" __global__ void bad(float* y) {
    unsigned r;
    __sass__(out(r)) {
        S2UR V0, SR_CTAID.X
        MOV $r, V0
    }
    y[threadIdx.x] = r;
}
""", expect="register_file_mismatch")
_example("bad_unit", "a member on V0", """
extern "C" __global__ void bad(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), out(r)) {
        FADD V0.x, $a, $a
        MOV $r, V0.x
    }
    y[i] = r;
}
""", expect="scratch_unit_access")
_example("bad_flow", "a RET in a block", """
extern "C" __global__ void bad(float* x) {
    int i = threadIdx.x;
    float v = x[i];
    __sass__(inout(v)) {
        FADD $v, $v, $v
        RET
    }
    x[i] = v;
}
""", expect="control_flow")
_example("bad_label", "a branch to a label the block lacks", """
extern "C" __global__ void bad(float* x) {
    int i = threadIdx.x;
    float v = x[i];
    __sass__(inout(v)) {
        FADD $v, $v, $v
        BRA elsewhere
    }
    x[i] = v;
}
""", expect="label")
_example("bad_elided", "FFMA with its addend left out", """
extern "C" __global__ void bad(const float* x, float* y) {
    int i = threadIdx.x;
    float a = x[i], r;
    __sass__(in(a), out(r)) {
        FFMA $r, $a, $a
    }
    y[i] = r;
}
""", expect="assemble")
_example("bad_empty", "an out binder and no rows", """
extern "C" __global__ void bad(float* y) {
    float r;
    __sass__(out(r)) {
    }
    y[threadIdx.x] = r;
}
""", expect="empty_body")


# ---------------------------------------------------------------- the data the readers share
def _entry(section: str, name: str, syntax_text: str, what: str, example: str = "",
           facts: Optional[List[Tuple[str, str]]] = None, **more: Any) -> Dict[str, Any]:
    e: Dict[str, Any] = {"id": anchor(section, name), "section": section, "name": name,
                         "syntax": syntax_text, "what": what}
    if example:
        e["example"] = example
    if facts:
        e["facts"] = [[k, v] for k, v in facts]
    e.update(more)
    return e


def _preset_entries() -> List[Dict[str, Any]]:
    from rsi_core import sched_presets as presets
    from . import syntax
    out = []
    olds: Dict[str, List[str]] = {}
    for old in presets.ALIASES:
        try:
            means = syntax.parse_binders(f"sched({old})").options.sched
        except Exception:                       # noqa: BLE001 - an old name a block no longer takes
            continue
        olds.setdefault(means, []).append(old)
    for name in syntax.BLOCK_SCHED_MODES:
        what, example = PRESETS[name]
        facts = [("Where", "a block, a request or the server's default" if name in syntax.SCHED_MODES
                  else "a block only"),
                 ("Default", "yes" if name == syntax.DEFAULT_SCHED_MODE else "no")]
        if name in syntax.BELOW_CONTRACT_MODES:
            facts.append(("Below NVIDIA's spacing", "yes, so the build is unverified"))
        if olds.get(name):
            facts.append(("Older names", ", ".join(sorted(olds[name]))))
        out.append(_entry("preset", name, f"sched({name})", what, example, facts))
    return out


def _reg_entries() -> List[Dict[str, Any]]:
    from .. import vsass
    old_of: Dict[str, List[str]] = {}
    for old, new in vsass.VREG_ALIASES.items():
        old_of.setdefault(new, []).append(old)
    out = []
    members = {1: "", 2: ".x .y (or .0 .1)", 4: ".x .y .z .w (or .0 to .3)", 8: ".0 to .7 (.x to .w for 0 to 3)"}
    for name, file, size in vsass.VREG_CLASSES:
        facts = [("File", "R" if file == "R" else "UR (uniform)"),
                 ("Registers", str(size))]
        if size > 1:
            facts.append(("Base", f"divisible by {size}"))
            facts.append(("Members", members[size]))
        if name in ("E", "O"):
            facts.append(("Base", "even" if name == "E" else "odd"))
        if old_of.get(name):
            facts.append(("Older spelling", ", ".join(f"{o}0" for o in sorted(old_of[name]))))
        sig = f"{name}0, {name}1, …" if size == 1 else f"{name}0 · {name}0{'.y' if size == 2 else '.w' if size == 4 else '.7'}"
        out.append(_entry("reg", name, sig, REGS[name], REG_EXAMPLES[name], facts))
    for name in vsass.VPRED_CLASSES:
        facts = [("File", "P (predicate)" if name == "VP" else "UP (uniform predicate)"), ("Registers", "1")]
        out.append(_entry("reg", name, f"{name}0, {name}1, …", REGS[name], REG_EXAMPLES[name], facts))
    return out


#: where the reference sizes the UTC (tcgen05) rows, since nvdisasm prints one UR per operand and so
#: hides the pairs: every UTC opcode of sm_100a's schema, then each one only sm_103a's has (UTCOMMA)
_WIDTH_ARCHS = ("sm_100a", "sm_103a")
#: the modifiers that change a UTC row's widths: UTCHMMA's mask is 256 bits under .2CTA and 64 under .WS, and its
#: tmem A 32 bits under .ASHIFT (test_sassref_coverage sizes every other modifier the schema's groups offer)
_WIDTH_MODS = ("2CTA", "WS", "ASHIFT", "WS.ASHIFT")
_REG_TOKEN = re.compile(r"\b(UR|R)(\d+)\b")
_LAST_PRED = re.compile(r",\s*U?P(?:\d+|T)$")
#: (key, read set, lines, rows) of the last computation that finished whole; a failure is never kept
_WIDTHS: Optional[tuple] = None


def _schema(arch: str) -> str:
    """``arch``'s schema, found as the width check finds it."""
    import os
    from rsi_core.paths import unit_root
    return os.path.join(unit_root("sass-isa"), "schemas", arch, "schema.json")


def _utc_rows(arch: str) -> Dict[str, Dict[str, Tuple[List[str], set]]]:
    """{opcode: {row: (its modifier order, every modifier value its variants' groups offer)}}: each distinct UTC
    row ``arch``'s schema prints (``sample_disasm`` without its guard). The order is modifier_order, or the
    groups' order where that is empty (sm_100a's UTCSHIFT), since it misses some (UTCQMMA's .2CTA)."""
    with open(_schema(arch), encoding="utf-8") as fh:
        variants = json.load(fh)["variants"]
    out: Dict[str, Dict[str, Tuple[List[str], set]]] = {}
    for v in variants.values():
        text = re.sub(r"^@!?U?P\w+\s+", "", (v.get("sample_disasm") or "").strip()).rstrip(" ;")
        root = text.split(".", 1)[0].split(" ", 1)[0]
        if root.startswith("UTC") and _REG_TOKEN.search(text):
            values = [val for g in v.get("modifier_groups") or () for val in (g.get("values") or {}).values()]
            order, have = out.setdefault(root, {}).setdefault(text, ([], set()))
            order.extend([] if order else list(v.get("modifier_order") or ()) or
                         [m for val in values for m in val.split(".")])
            have.update(values, v.get("modifier_order") or ())
    return dict(sorted(out.items()))


def _modded(opc: str, mod: str, order: List[str]) -> str:
    """``opc`` with each part of ``mod`` where ``order`` puts it among the parts it has, else last."""
    parts = opc.split(".")
    for m in mod.split("."):
        parts.insert(next((k for k, p in enumerate(parts) if k and m in order and p in order
                           and order.index(p) > order.index(m)), len(parts)), m)
    return ".".join(parts)


def _block_row(fn, foot, text: str) -> str:
    """``text`` as a block writes it: its k-th register a scratch register of the width ``fn`` (the bind's width
    check) gives it, named for its position (UD0, UV2), except idesc, the high half of the pair before it (UD3.y;
    a 32-bit tmem before it is then that pair's UD3.x), and its predicates scratch ones. Raises VsassError unless
    the width check and the bind's free-register proof ``foot`` both accept the block row."""
    from .. import vsass
    from .widths import check_scratch_text
    probes = iter(range(9001, 9100))
    probed = _REG_TOKEN.sub(lambda m: f"{'UV' if m.group(1) == 'UR' else 'V'}{next(probes)}", text)
    model = fn(probed)
    sizes = [model[t].width if t in model else 0 for t in re.findall(r"\bU?V9\d{3}\b", probed)]
    cls_of = {(f, s): n for n, f, s in vsass.VREG_CLASSES if n not in ("E", "O")}
    names: List[str] = []
    for k, m in enumerate(_REG_TOKEN.finditer(text)):
        if names and text[:m.start()].endswith("idesc["):
            names[-1] = re.sub(r"^UV(\d+)$", r"UD\1.x", names[-1])
            names.append(names[-1].split(".")[0] + ".y")
        elif (m.group(1), sizes[k]) in cls_of:
            names.append(f"{cls_of[m.group(1), sizes[k]]}{k}")
        else:
            raise vsass.VsassError(f"no scratch register is {sizes[k] * 32} bits of {m.group(1)}", None,
                                   "unknown_operand_width")
    it = iter(names)
    block = re.sub(r"\b(U?)P(\d+)\b", r"\1VP\2", _REG_TOKEN.sub(lambda m: next(it), text))
    check_scratch_text(block, fn)
    foot(vsass.scratch_to_flat(block))
    return block


def _width_line(fn, foot, samples: Dict[str, Tuple[List[str], set]], shown: List[str]) -> str:
    """One opcode's block rows, whole: each schema row, the row without a trailing mask register, and each of
    those under each of _WIDTH_MODS and with a real predicate where that changes a width, then the forms the
    bind's checks refuse. Each row also goes to ``shown``."""
    from .. import vsass
    rows: List[str] = []
    refused: List[str] = []

    def block(text: str, label: str) -> Optional[str]:
        try:
            return _block_row(fn, foot, text)
        except vsass.VsassError as e:
            if f"{label} ({e.code or e})" not in refused:
                refused.append(f"{label} ({e.code or e})")
            return None

    def show(row: Optional[str], like: Optional[str] = None) -> None:
        # a form joins only when its operands differ from the form it varies, the last predicate read as UPT
        def ops(r: str) -> List[str]:
            return split_operands(re.sub(r"UVP\d+$", "UPT", r).split(" ", 1)[1])
        if row is not None and row not in rows and (like is None or ops(row) != ops(like)):
            rows.append(row)

    for text, (order, have) in samples.items():
        opc, ops = text.split(" ", 1)
        ops = split_operands(ops)
        shapes = [(text, "")]
        if len(ops) > 2 and _LAST_PRED.search(text) and re.fullmatch(r"UR\d+", ops[-2]):
            shapes.append((f"{opc} {', '.join(ops[:-2] + ops[-1:])}", " without its mask"))
        for shape, gone in shapes:
            upt = _LAST_PRED.sub(", UPT", shape)
            plain = block(upt, opc + gone)
            show(plain)
            for mopc in [opc] + [_modded(opc, m, order) for m in _WIDTH_MODS if m in have]:
                moded = plain if mopc == opc else block(upt.replace(opc, mopc, 1), mopc + gone)
                show(moded, plain)
                if _LAST_PRED.search(shape):
                    show(block(_LAST_PRED.sub(", UP0", upt.replace(opc, mopc, 1)), mopc + gone + " with UVP0"),
                         moded or plain)
    shown.extend(rows)
    return "; ".join(rows) + (f"; refused by the bind: {', '.join(refused)}" if refused else "") \
        if rows else "no block row passes the bind's checks: " + ", ".join(refused)


def _width_lines(*, strict: bool = False) -> Tuple[List[Tuple[str, str]], List[str]]:
    """([(opcode, its rows), ...], every row they show) for each UTC opcode of _WIDTH_ARCHS, on the first arch
    that has it. The bind's own width check and free-register proof size them, on a private owner of that
    arch's R/W tiers (regflow_edge.rw_owner), so help never waits for a bind's tier lock, replaces the tiers a
    bind loaded or keeps the owner's tables. Kept on the tables the owners load and held to the bytes of
    the schemas and tables read (rsi_core.identity)."""
    global _WIDTHS
    import time
    from rsi_core import identity
    from . import bind_core, regflow_edge
    from .widths import width_fn
    key = tuple(regflow_edge.rw_owner(arch, sources=True) for arch in _WIDTH_ARCHS)
    if _WIDTHS is not None and _WIDTHS[0] == key and _WIDTHS[1].current():
        return _WIDTHS[2], _WIDTHS[3]
    started = time.time_ns()
    rw = regflow_edge.stall_mods()["sass_rw"]
    out: List[Tuple[str, str]] = []
    shown: List[str] = []
    failed = False
    for arch in _WIDTH_ARCHS:
        with regflow_edge.rw_owner(arch).activate():
            rows = {root: r for root, r in _utc_rows(arch).items() if all(root != o.split()[0] for o, _ in out)}
            fn, foot = width_fn(arch, rw=rw), bind_core._pool_parsers(set(), set(), set(), set())[2]
            for root, samples in rows.items():
                name = root if arch == _WIDTH_ARCHS[0] else f"{root} ({arch})"
                try:
                    out.append((name, _width_line(fn, foot, samples, shown)))
                except Exception as e:      # noqa: BLE001 - one opcode's failure degrades its own line
                    if strict:
                        raise
                    failed = True
                    out.append((name, f"not computed ({type(e).__name__}: {e})"))
    reads = identity.Reads.of([_schema(a) for a in _WIDTH_ARCHS] + [p for pair in key for p in pair if p],
                              started_ns=started)
    if not failed and reads is not None:
        _WIDTHS = (key, reads, out, shown)
    return out, shown


def _width_entries(*, strict: bool = False) -> List[Dict[str, Any]]:
    try:
        lines, rows = _width_lines(strict=strict)
    except Exception as e:                  # noqa: BLE001 - the entry degrades, never the reference
        if strict:
            raise
        lines, rows = [("Unavailable", f"the widths could not be computed ({type(e).__name__}: {e})")], []
    return [_entry(
        "operand", "UTC widths", "UTC (tcgen05) rows: " + ", ".join(root for root, _ in lines),
        f"Each UTC row as a block writes it, sized by the bind's own checks on {_WIDTH_ARCHS[0]} (another arch "
        "where named). nvdisasm prints one UR per operand, so it hides the pairs: UV is 32 bits, UD 64, UQ 128, "
        "UX 256, and any free number works. idesc is the register after the tmem pair before it, written as "
        "that pair's .y. Modifiers go in nvdisasm's order (UTCOMMA.2CTA.BLOCK16 binds, UTCOMMA.BLOCK16.2CTA is "
        "refused), and a modifier, or a real predicate (UVP0) for UPT, that no row shows changes no width, except "
        "UTCHMMA.4X (sm_100a) and UTCHMMA.BLOCK16 (sm_103a), which the bind's checks refuse.",
        next((r for r in rows if r.startswith("UTCQMMA ")), ""), lines, rows=rows)]


def _span_entries() -> List[Dict[str, Any]]:
    from . import syntax
    lim = syntax._CONTROL_LIMITS
    ranges = {"S": f"0 to {lim['stall']}", "Y": "present or absent",
              "W": "0 to 5, or -", "R": "0 to 5, or -", "B": "a comma list of 0 to 5, or -"}
    return [_entry("span", k, sig, what, ex, [("Values", ranges[k]),
                                               ("Required", "yes" if k == "S" else "no")])
            for k, (sig, what, ex) in SPAN.items()]


def _flow_entries() -> List[Dict[str, Any]]:
    from . import syntax
    out = [_entry("flow", name, name, what, ex, [("In a block", "allowed")])
           for name, (what, ex) in FLOW_ALLOWED.items()]
    for root in sorted(syntax.CONTROL_FLOW_OPCODES - {"BRA", "EXIT"}) + ["BRA.INC", "BRA.DEC", "BRA.CONV"]:
        out.append(_entry("flow", root, root, FLOW_REFUSED[_flow_key(root)], "",
                          [("In a block", "refused (control_flow)")]))
    return out


def _flow_key(opcode: str) -> str:
    """The reason syntax.control_flow_refusal gives ``opcode``, by its key in syntax._CONTROL_FLOW_WHY."""
    from . import syntax
    from ..sasstext import base_opcode
    base, mods = base_opcode(opcode), opcode.split(".")[1:]
    key = base
    if base == "BRA":
        key = next((f"BRA.{m}" for m in mods if f"BRA.{m}" in syntax._CONTROL_FLOW_WHY
                    or f"BRA.{m}" in syntax._WHY_KEY), "BRA")
    return syntax._WHY_KEY.get(key, key)


def _stage_entries() -> List[Dict[str, Any]]:
    from .errors import STAGE_CODES
    return [_entry("stage", code, code, STAGES[stage], "", [("Stage", stage)])
            for stage, code in STAGE_CODES.items()]


#: how each REFUSALS stage reads on the page
_STAGE_WORDS = {"trace": "a block trace", "op": "the server, before the engine runs"}


# A refusal's example: what the code it names looks like.
REFUSAL_EXAMPLES: Dict[str, str] = {
    # CUDA 13.5 lowers %locality_domain to a table read (sides.md at tag archive-tier1-20261129 2.2): byte
    # VIRTID[28:22] of c[0x0][0x40..0xbf], its nibble chosen by VIRTID[21]; in the nibble bit 0 is the
    # domain and bit 2 the supplemental flag
    "driver_locality_table": (
        "S2R R4, SR_VIRTID\n"
        "SHF.R.U32.HI R7, RZ, 0x16, R4\n"
        "LOP3.LUT R7, R7, 0x7f, RZ, 0xc0, !PT\n"
        "LDC.U8 R7, c[0x0][R7+0x40]\n"
        "SHF.R.U32.HI R4, RZ, 0x13, R4\n"
        "LOP3.LUT R4, R4, 0x4, RZ, 0xc0, !PT\n"
        "SHF.R.U32.HI R7, RZ, R4, R7\n"
        "LOP3.LUT R5, R7, 0x1, RZ, 0xc0, !PT  // domain: bit 0 of the nibble\n"
        "LOP3.LUT R6, R7, 0x4, RZ, 0xc0, !PT  // supplemental: bit 2"),
}


def _refusal_entries() -> List[Dict[str, Any]]:
    from .errors import STAGE_CODES
    from .force import FORCEABLE
    out = []
    for code in sorted(REFUSALS):
        stage, what, fix = REFUSALS[code]
        facts = [("Stage", STAGE_CODES.get(stage) or _STAGE_WORDS[stage]), ("Fix", fix)]
        if code in FORCEABLE:
            facts.append(("With force", FORCEABLE[code][:1].upper() + FORCEABLE[code][1:] + "."))
        out.append(_entry("refusal", code, code, what, REFUSAL_EXAMPLES.get(code, ""), facts))
    return out


def entries(*, require_widths: bool = False) -> List[Dict[str, Any]]:
    """Every entry, section by section, in the page's order."""
    from . import rewrite, syntax
    out: List[Dict[str, Any]] = []
    for tok in rewrite.KSCOPE_TOKENS:
        sig, what, ex = CONSTRUCTS[tok]
        out.append(_entry("constructs", tok, sig, what, ex))
    for role in syntax.ROLES:
        sig, what, ex = ROLES[role]
        out.append(_entry("binder", role, sig, what, ex))
    sig, what, ex = ARRAY_BINDER
    out.append(_entry("binder", "array", sig, what, ex,
                      [("Length", f"1 to {_arrays.MAX_ELEMS} elements, at most {_arrays.MAX_BYTES} bytes"),
                       ("Element", "4, 8 or 16 bytes")]))
    out.append(_entry("binder", "reserved", "reserved names",
                      "A declared binder's variable cannot be named "
                      + ", ".join(sorted(syntax.GLUE_NAMES)) + f" or start with {syntax.GLUE_NAME_PREFIX}: "
                      "the rewriter gives the block's own glue those names. A block that declares an array, "
                      "such as inout(v[8] = p), also keeps " + ", ".join(sorted(syntax.ARRAY_GLUE_NAMES))
                      + f" and {syntax.ARRAY_GLUE_PREFIX}v, the declared array's name after "
                      + f"{syntax.ARRAY_GLUE_PREFIX}, for itself. Rename the variable, and the binder takes it "
                      "as usual.",
                      "in(lm_val = x)"))
    for suffix, bits in syntax.WIDTH_SUFFIX.items():
        sig, what, ex = WIDTHS[suffix]
        units = bits // 32
        facts = [("Size", f"{bits} bits, {bits // 8} bytes"),
                 ("Units", "$x" if units == 1 else ("$w.lo, $w.hi (128 bits each)" if bits == 256
                                                    else f"$x.0 to $x.{units - 1}"))]
        out.append(_entry("width", suffix, sig, what, ex, facts))
    sig, what, ex = ALIGN_WIDTH
    out.append(_entry("width", syntax.ARRAY_ALIGN_SUFFIX, sig, what, ex,
                      [("Size", "a multiple of 16 bytes"), ("Units", "$v.q0, $v.q1, ... (128 bits each)")]))
    sig, what, ex = ARRAY_HELPER
    out.append(_entry("width", syntax.ARRAY_HELPER_SUFFIX, sig, what, ex,
                      [("Same as", "role(v[N]), the array binder"),
                       ("Elements", "$v[0] to $v[N-1]"),
                       ("Count", f"the array's length, 1 to {_arrays.MAX_ELEMS}, checked by the compile")]))
    for word in syntax.OPTION_WORDS:
        sig, what, ex = OPTIONS[word]
        out.append(_entry("option", word, sig, what, ex))
    out += _preset_entries()
    for name, (sig, what, ex) in OPERANDS.items():
        out.append(_entry("operand", name, sig, what, ex))
    out += _width_entries(strict=require_widths)
    out += _reg_entries()
    out += _span_entries()
    for name, (sig, what, ex) in DIRECTIVES.items():
        out.append(_entry("directive", name, sig, what, ex))
    out += _flow_entries()
    out += _stage_entries()
    out += _refusal_entries()
    return out


# The rules a block follows that no single entry states, for the agent text (the page's guide says them in
# prose). Plain sentences, each one fact.
RULES: Tuple[str, ...] = (
    "Write each row as nvdisasm prints it, every source operand included; a trailing ';' is allowed. A short form that "
    "leaves a source out refuses (assemble), because the assembler would fill it with RZ or PT.",
    "A block goes in a .cu file, in an extern \"C\" kernel or a device function it inlines into. Arches: "
    + ", ".join(_FULL_ARCHS) + ", and " + " and ".join(_DESC_ARCHS) + ", where a global-memory row reads a "
    "hidden descriptor (write it plain or with desc[AUTO]), LD/ST/ATOM/RED/CCTL refuse and sched(exact) "
    "refuses.",
    "A binder is 4, 8, 16 or 32 bytes (32 only with _2x128), or an array of 4, 8 or 16-byte elements whose "
    "length is known when the kernel compiles, named $v[i] with a literal i; pack smaller values into 32 bits. "
    "A binder "
    "cannot be a predicate: use "
    "VP or UVP scratch. Never write R1, an in binder, RZ or URZ.",
    "out(x) must be written, unguarded, on every path that reaches the block's end. A scratch register must "
    "be written before it is read on every path, the first loop iteration too.",
    "One scratch name is one register (or one aligned group) for the whole block. A wide operand starts on a "
    "member aligned to its width, in the register file the instruction takes.",
    "A row without a span is scheduled. A pinned stall is never changed, except that cycles(t) raises the "
    "last row's stall to at least 2; the scheduler may add a needed wait to its B field. The warnings say "
    "both. A pinned stall below the floor refuses (REFUSED_SCHED) in "
    "nvidia_mimicry and conservative, and ships in exact.",
    "The preset comes from the block's sched(...), else the request's mode, else the server's setting "
    "sched_default, else nvidia_mimicry. Every block of one build must end up with the same preset, and a "
    "block without sched(...) takes the request's, so name it in every block or in none. hardware and "
    "nvidia_mimicry+rows are block-only and mark the build unverified.",
    "Control flow stays in the block: BRA, BRA.U, BRA.U.ANY and BRA.DIV to a label of the same block, plain "
    "EXIT (ends the thread, so later write-backs and stores do not run), and BAR.SYNC with one constant id. "
    "A row after an unconditional BRA or EXIT needs a label a branch reaches.",
    "A block with raw .word rows needs arch(...) and sched(exact), every text row needs a span, and the "
    "build is marked unverified. A word may not touch a binder's register.",
    "force turns the refusals marked 'with force' into warnings and marks the build unverified; every other "
    "refusal stands.",
    "A refusal is {ok: false, stage, code, error, hint?, detail?}. A build refusal's code is its stage "
    "(REFUSED_BIND and the others in the stage list) and detail.code is its entry in the refusal list. A "
    "refusal before the build (the source rewrite, a block trace or the server) has that entry's code in "
    "code itself. Branch on detail.code when it is there, else on code.",
)


def reference(*, require_widths: bool = False) -> Dict[str, Any]:
    """The whole reference. A release requires every UTC width computation to finish so a temporary
    failure cannot become the help every person reads until the next release."""
    return {"schema": SCHEMA, "sections": [dict(s) for s in SECTIONS], "entries": entries(require_widths=require_widths),
            "rules": list(RULES), "examples": {k: dict(v) for k, v in EXAMPLES.items()},
            "arches": {"full": list(_FULL_ARCHS), "hidden_desc": list(_DESC_ARCHS)}}


def _one_line(e: Dict[str, Any]) -> str:
    """One entry on one line: its name, how it is written, what it does, its facts and its example."""
    parts = [e["name"]]
    if e.get("syntax") and e["syntax"] != e["name"]:
        parts.append(e["syntax"])
    parts.append(e["what"])
    parts += [f"{k}: {v}." if not v.endswith(".") else f"{k}: {v}" for k, v in e.get("facts") or []]
    line = "- " + " | ".join(parts)
    ex = e.get("example") or ""
    if "\n" in ex:
        return line + " | e.g.\n" + "\n".join("    " + x for x in ex.split("\n"))
    return line + (f" | e.g. {ex}" if ex else "")


def _block_of(source: str) -> str:
    """A refusing example's __sass__ block alone, from its header to its closing brace."""
    lines = source.rstrip("\n").split("\n")
    i = next(k for k, ln in enumerate(lines) if "__sass__(" in ln)
    indent = len(lines[i]) - len(lines[i].lstrip())
    j = next(k for k in range(i + 1, len(lines)) if lines[k].strip() == "}" and
             len(lines[k]) - len(lines[k].lstrip()) == indent)
    return "\n".join(ln[indent:] for ln in lines[i:j + 1])


def agent_text(data: Optional[Dict[str, Any]] = None) -> str:
    """The reference for an agent, whole, as ``GET /api/inline_sass_reference.txt`` serves it: the words a
    block takes (words_text) and then every refusal code (refusals_text). Built from reference(), so it lists
    exactly what the page lists, in fewer words: a refused control-flow row is grouped with the others that
    share its reason, two common fixes are written once, and a refusing example shows its block alone. MCP
    serves its two parts as two help topics, because one MCP reply holds 64 KiB and the whole is longer."""
    return words_text(data) + "\n" + "\n".join(_refusal_lines()) + "\n"


def refusals_text() -> str:
    """MCP ``help {topic: "inline_sass_refusals"}``: every refusal code by stage, with its fix."""
    return "\n".join([f"Inline SASS refusal codes ({SCHEMA}): every code a __sass__ block's build can refuse "
                      "with, from the engine's own tables. The words a block takes are help {topic: "
                      "\"inline_sass_reference\"}.", ""] + _refusal_lines()) + "\n"


def words_text(data: Optional[Dict[str, Any]] = None) -> str:
    """MCP ``help {topic: "inline_sass_reference"}``: the grammar, the rules, every entry but the refusal
    codes one per line, and the example kernels with what a build does with each."""
    if data is None:
        data = reference()
    out = [f"Inline SASS reference ({SCHEMA}): every word a __sass__ block and its neighbours take, from the "
           "engine's own tables. Every refusal code, with what it means and its fix, is in help {topic: "
           "\"inline_sass_refusals\"}. People see both in the web UI's inline SASS reference page.",
           "",
           "GRAMMAR",
           "__sass__( item, ... ) { row* } [else { CUDA }]",
           "item := role[width](name) | role[width](name = expr) | option",
           "role := in | out | inout; width := " + " | ".join(
               e["name"] for e in data["entries"] if e["section"] == "width"),
           "option := " + " | ".join(e["syntax"] for e in data["entries"] if e["section"] == "option"),
           "row := [{span}] [@guard] OPCODE operand, ... [{span}] | label: | .mark name | .begin name | "
           ".end name | .word hex | #if, #ifdef, #ifndef, #elif, #else or #endif, alone on its line",
           "span := {S<0-15> [Y] [W<0-5|->] [R<0-5|->] [B<0-5,...|->]}",
           "",
           "RULES"]
    out += [f"- {r}" for r in data["rules"]]
    for sec in data["sections"]:
        rows = [e for e in data["entries"] if e["section"] == sec["id"]]
        if sec["id"] == "refusal":
            continue
        out += ["", f"{sec['title'].upper()} ({sec['blurb']})"]
        if sec["id"] == "flow":
            allowed = [e for e in rows if e["facts"][0][1] == "allowed"]
            out += [_one_line(dict(e, facts=[])) for e in allowed]
            refused: Dict[str, List[str]] = {}
            for e in rows:
                if e not in allowed:
                    refused.setdefault(e["what"], []).append(e["name"])
            out += [f"- {', '.join(names)} | refused (control_flow): {why}" for why, names in refused.items()]
            continue
        out += [_one_line(e) for e in rows]
    out += ["", "EXAMPLES (each built by the tests on the arches it names; a refusing one shows its block)"]
    for ex in data["examples"].values():
        ok = ex["expect"] == "ok"
        verdict = "builds" if ok else f"refuses with detail.code {ex['expect']}"
        out += ["", f"{ex['id']}: {ex['title']}; {verdict} on {', '.join(ex['arches'])}",
                ex["source"].rstrip("\n") if ok else _block_of(ex["source"])]
    return "\n".join(out) + "\n"


def _refusal_lines() -> List[str]:
    from .errors import STAGE_CODES
    from .force import FORCEABLE
    out = ["REFUSAL CODES (a refusal's code, by the stage it usually refuses at; [rebuild] means: "
           f"{_REBUILD} [report] means: {_REPORT})"]
    words = {_REBUILD: "[rebuild]", _REPORT: "[report]"}
    by_stage: Dict[str, List[str]] = {}
    for code in sorted(REFUSALS):
        stage, what, fix = REFUSALS[code]
        line = f"- {code}: {what} Fix: {words.get(fix, fix)}"
        if code in FORCEABLE:
            line += f" With force: {FORCEABLE[code]}."
        by_stage.setdefault(stage, []).append(line)
    for stage in [*STAGE_CODES, *_STAGE_WORDS]:
        if by_stage.get(stage):
            out += [f"{STAGE_CODES.get(stage) or _STAGE_WORDS[stage]}:"] + by_stage[stage]
    return out
