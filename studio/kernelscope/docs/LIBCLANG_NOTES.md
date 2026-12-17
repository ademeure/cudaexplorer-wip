# libclang AST notes (CUDA/C++ via `clang.cindex`, libclang 18)

Empirically confirmed against representative kernels (see `tests/kernels`). These
are the facts the splitter relies on.

## Setup quirks
- The pip `libclang` wheel's `.so` omits a few niche exported symbols; the
  bindings probe every symbol at load and abort. Set
  `clang.cindex.Config.compatibility_check = False` before first use. (`clang_setup.py`.)
- **`libclang-cpp.so` is not libclang.** It is the full Clang C++ API, not the
  stable C API `clang.cindex` binds, and it has no `clang_getNullCursor` —
  cindex loads it happily and the first parse dies with
  `AttributeError: undefined symbol: clang_getNullCursor`, nowhere near
  `clang_setup.py`. Debian ships it next to the real thing
  (`/usr/lib/x86_64-linux-gnu/libclang-cpp.so.21.1`) and the
  `libclang-*.so*` system glob matches it. It passed the version-scored first
  pass only because no version reads out of "libclang-cpp", and was then
  returned by the last-resort pass, which takes the highest-sorting hit of the
  same globs — "cpp" sorts after every digit. Fixed by
  `clang_setup._glob_libclang`, which drops `libclang-cpp*` from every glob
  (test: `tests/test_cuda_mode.py::test_libclang_cpp_is_never_selected`).
  Reachable on any host with no matching clang resource dir and no pip wheel;
  the workaround used to be setting `LINEINFO_SPLIT_LIBCLANG` by hand.
- `clang` (bindings) and `libclang` (native) must share a major version (we pin 18).
- Parse with `-x cuda --cuda-device-only -nocudainc -std=c++17` plus a
  force-included shim that `#define`s the CUDA qualifiers to `annotate`
  attributes / nothing and declares the builtin variables (shim mode; the
  real-headers mode and the shim's stand-ins are in PARSE_MODES.md). Object-like
  macros that expand to nothing **do not shift** reported file offsets, so
  source ranges stay pristine for splicing. Until 2026-08-19 the shim parse was
  `-x c++` (host target): that rejected inline-PTX `asm` constraints such as
  `"=f"`, which the nvptx64 target of the CUDA-language parse accepts.

## Node structure
- **Glue layers**: implicit casts / lvalue-to-rvalue / decay appear as
  `UNEXPOSED_EXPR` wrappers with a single child. `PAREN_EXPR` wraps parenthesized
  exprs. Traverse both transparently (`unwrap`).
- **`BINARY_OPERATOR`**: children `[lhs, rhs]`. libclang exposes **no opcode**, so
  recover the operator as `src[lhs.extent.end : rhs.extent.start].strip()`. This
  covers arithmetic, comparison, logical (`&&`/`||`), bitwise, shift, **and plain
  assignment `=`**.
- **`COMPOUND_ASSIGNMENT_OPERATOR`**: like binary, op recovered the same way
  (`+=`, `-=`, …). Distinct kind from `=`.
- **`UNARY_OPERATOR`**: one child. Prefix op = `src[node.start : child.start]`,
  postfix op = `src[child.end : node.end]` (distinguishes `-x`/`~x` from `x++`).
- **`ARRAY_SUBSCRIPT_EXPR`**: children `[base, index]`. Result is an lvalue (a load
  when read).
- **`CALL_EXPR`**: children `[callee, arg0, arg1, …]`. The callee is the first
  child (an (unexposed) `DECL_REF_EXPR` to the function). Hoist args; keep callee
  text.
- **`MEMBER_REF_EXPR`**: child `[base]`; member text = `src[base.end : node.end]`
  (`.x` or `->x`). Treated as a leaf in v1 to avoid over-splitting builtins like
  `threadIdx.x`.
- **`CONDITIONAL_OPERATOR`**: children `[cond, then, else]`. Split `cond` only;
  keep branches inline to preserve conditional evaluation.
- **Casts** (`CSTYLE_CAST_EXPR`, `CXX_STATIC_CAST_EXPR`, functional): operand is
  the **last** child. Reconstruct as `prefix + operand + suffix` where
  `prefix = src[node.start : operand.start]` and
  `suffix = src[operand.end : node.end]` — this handles both `(T)x` (empty
  suffix) and `static_cast<T>(x)` (suffix `)`).

## Value category
Not exposed by libclang; inferred structurally: `DECL_REF_EXPR`,
`ARRAY_SUBSCRIPT_EXPR`, deref `UNARY_OPERATOR`, `MEMBER_REF_EXPR`, string literals
→ lvalue; everything else → rvalue. Only used to decide whether a node may be
replaced by a by-value temporary.

## Error resilience
A statement that references undeclared identifiers does **not** form a clean
subtree — the whole statement is effectively dropped from the cursor children.
So: (a) collect error-diagnostic offsets and skip any statement overlapping one,
and (b) wrap each per-statement transform in try/except and fall back to the
original text. The splitter must never emit broken code for a statement it
couldn't fully understand.
