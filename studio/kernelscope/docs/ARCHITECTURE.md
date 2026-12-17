# Architecture and reliability model

## The one thing to know

**The splitter is an *untrusted* source-to-source transform; the *verifier* is the
trusted component.** Source-to-source rewriting of C++/CUDA cannot be proven
correct by construction (the language is too large), so we do not rely on the
transform being right. Instead, **every split is validated against the original by
the compiler itself**: compile both with identical flags, disassemble, and compare
the SASS instruction streams byte-for-byte. The public entry point
(`split_verified`) only ever returns:

1. a split whose SASS is **verified byte-identical** to the original, or
2. (worst case) the **original unchanged**.

It can never return an unverified guess. This is the same idea as a
*translation-validated* compiler pass: the optimization may be heuristic, but a
checker guarantees the output. So "is it reliable?" has a precise answer: **the
output is guaranteed to be SASS-identical to your kernel, or it's your kernel.**

## Data flow (the stack)

```
 source.cu
    │  clang_setup + cuda_shim          parse .cu as host C++ (no CUDA headers
    ▼                                    needed); libclang gives an AST with exact
 AST (libclang)                          byte-range source locations
    │  split_xform.Splitter.tr()        recursive, deterministic decomposition of
    ▼                                    each compute statement into atomic temps
 split.cu  +  parts[]                    + JSON provenance: split-line → orig range
    │  verify.split_verified            ── THE GUARANTEE ──────────────────────────
    │    nvcc -lineinfo -O3 (orig,split); nvdisasm; diff SASS per function
    │    identical?  yes → use it.  no → drop diverging statements, re-verify.
    ▼
 verified split.cu (SASS == original)
    │  nvtools.disasm (nvdisasm -g)     per-instruction (addr, sass, source line)
    │  regmap.build_register_map        register ↔ sub-expression (optimized, static)
    ▼
 webui/data/<kernel>.json               original + split source, sub-expression
                                         provenance, SASS, line↔part + register map
```

The modules are `clang_setup` (loads libclang), `cuda_shim` (parses `.cu` as host
C++), `splitter` with `split_xform`, `split_emit` and the other `split_*` modules
(the transform), `nvtools` (the nvcc and nvdisasm wrappers), `verify` (the
guarantee and granularity), `regmap` (the register mapping), and `pipeline` and
`cli`.

## Inside the splitter

`tr(node, need_lvalue)` walks the clang AST and returns `(emitted_lines,
result_text)`. The design choices that make it as reliable as a heuristic transform
can be, and easy to audit:

- **Leaf source text is copied verbatim by exact byte range** (`a[i]`,
  `blockIdx.x`, literals). We never re-print operands, so the user's exact code is
  preserved — no spacing/precedence drift.
- **Only the glue is synthesized**, and minimally: temp declarations
  (`float tN = …`), operators (extracted via the clang **tokenizer**, so comments
  can't corrupt them), and reconstructed `[]`/`()`/casts. Each emitted line is a
  *single* operation over temps/leaves, so there is no operator-precedence
  ambiguity in generated code; inline-kept operands are parenthesized defensively.
- **Correctness rules** (see [DESIGN.md](DESIGN.md)): association preserved (no FP reassoc),
  left-to-right order, `&&`/`||` RHS never pre-hoisted, `?:` lowered to `if/else`
  so branches split while staying conditional, lvalue contexts preserved, types
  emitted explicitly (what `auto` would deduce).
- **Fail-safe by default**: anything not understood is left inline; a per-statement
  `try/except` means one weird statement can never corrupt the file; statements
  overlapping a parse error are skipped.

None of this *has* to be perfect, because the verifier is the backstop. But the
better the transform, the more statements split successfully. Every sample kernel
and feature fixture splits fully with byte-identical SASS
([FINDINGS.md](FINDINGS.md)).

## Encoding correctness

libclang reports **byte** offsets; the splitter works on **raw bytes** end-to-end
so a multi-byte character (e.g. an em-dash in a comment) cannot shift slicing.
Provenance offsets are converted to character offsets for the (str-indexed) UI.

### Project files must be UTF-8

The artifact keeps each file as text (`orig_source`), and a rebuild, a checkout, a share or a side compile
writes that text back and compiles it. A file that is not UTF-8 could only be kept with its unreadable bytes
replaced (U+FFFD), which changes the program when such a byte sits in a string literal. So both phases refuse
such a file by name before they store anything:

- The split refuses it in `splitter.prepare_tree_split`, and `splitter.split_source` refuses it for the
  single-file splits of `crossval`, `trace`, `explain`, `verify.split_verified` and the block trace. Phase A
  refuses it in `pipeline._build_artifact_unsplit` and `pipeline._unsplit_file_set`. Each raises
  `source_text.SourceNotUtf8`, code `source_not_utf8`.
- Every CLI verb refuses its source before it parses or compiles anything (`cli._refuse_sources_not_utf8`,
  `cli._cubin_of`, and `pipeline.run_pipeline` per source), and so do the serve's trace, its preview and
  crossval (`source_text.file_refusal`).
- The block trace checks every compile of its twins against the files that compile read under the person's
  directory, as named by the line markers of the preprocessed text
  (`inline_sass/blocktrace.py:_headers_read_refusal`). A header there that is not UTF-8 is refused by name,
  and nothing that compile built is used. A header whose status changed after the compile began is refused
  as `source_changed`, because its bytes may not be the ones nvcc read.

The refusal's message names the file and the line, byte offset and value of its first unreadable byte, and
asks for the file to be saved as UTF-8. The serve's build reply carries that code with `file`, `line`,
`offset` and a `hint`, and the CLI prints it with no traceback and exits with status 2. A compile that fails
on such a file is answered by the refusal instead of nvcc's "invalid multibyte character sequence"
(`pipeline.not_utf8_in_failure`).

The refusal covers only the person's own files, the ones under the project root (or, for a single-file
split, under the source's directory). A header outside them, such as the toolkit's, CUB's, Thrust's,
CUTLASS's or any library's on an `-I`, compiles with its own bytes as nvcc reads it, and a page that shows
its text decodes it for display only, with replacement characters (`library_sources.read`,
`pipeline_rows._collect_library_files`). It is never stored as a source or compiled from that text. The
single-file split and the block trace, which only read a header through libclang and nvcc, also let a header
under the project compile with its own bytes when the compile found it only through an `-I` into a
subdirectory of the project, such as a vendored `third_party/lib`. One found beside the including file, or
through an `-I` that is the project directory itself, is still refused. `source_text.refuse_files_under`
tells the two apart by the directory in which each inclusion was found (`include_origin.py`). Paths that
store a header as text (the tree split, phase A's file set and a saved state's copy) refuse it wherever it
was found.

The serve's file watch (`serve/watch.py`) refuses such a file the same way: an add answers 400 with those
fields, a change arrives as an event with them and no text, and a sync neither reads nor writes the file. A
read that a save moved underneath, or one that ends inside a character because it caught a save between two
writes, is not yet the file's own, so an add answers "try again" and a pass emits nothing until the file's
(mtime, size) has held. The web UI reads every file it shows, builds, sends or writes back through
`pairfolder.js:utf8FileText`, a strict UTF-8 decode that refuses in the same words, never through
`File.text()`, which replaces such a byte. A Latin-1 byte in a comment is refused too, because keeping the
person's text exactly matters more than building it.

## What is *not* guaranteed (and is flagged, never hidden)

- **Register↔variable mapping for optimized code** is a labeled best-effort (no
  register debug info exists at `-O3`; see `REGISTER_MAPPING.md`). It is separate
  from the SASS-identity guarantee above.
- **`if`/`for`/`while` conditions are not split** — hoisting them perturbs ptxas
  scheduling (verified), so they are deliberately left whole.
- **Loop unrolling** can make a register's "home" ambiguous; flagged, not guessed.
