# The NVRTC build path

CUDA Explorer can build a kernel with NVRTC, NVIDIA's runtime compiler, instead of nvcc. NVRTC runs
in a warm server that is already loaded, so a build starts no compiler process. For a small kernel
that halves the time from an edit to its SASS. The path takes single-file device code only: a
source that includes anything, has host code, or needs a flag NVRTC lacks builds with nvcc.

## Choosing the compiler

Each kernel's build record (`<workdir>/<name>/launch_spec.json`, field `build.compiler`) holds one
of three choices.

| Choice | What a build does |
|---|---|
| `auto` (the default, also when the record names none) | NVRTC when the source is eligible, nvcc otherwise. A source NVRTC fails on is rebuilt with nvcc, so `auto` never changes whether a build succeeds. |
| `nvcc` | Always nvcc. |
| `nvrtc` | Always NVRTC. A source NVRTC cannot build here (an include, host code, a flag it lacks) is refused in one sentence that says why and names the other choices. |

The page sets it with the Compiler select at the top of the Compiler settings card. The
`launch_spec` op sets it over HTTP (`/api/launch_spec`) and MCP, as `{"name": ..., "build":
{"compiler": "nvrtc"}}`, and `null` clears it back to `auto`. Every build reply, and the MCP brief
reply, carries `compiler`: the choice, the compiler used, and when `auto` used nvcc, why.

The choice is read where the source lives (`nvrtc_path.choice_for`), so every compile of a kernel
uses it: both build phases, the background proof and the inline SASS op. A build reads it once when
it starts (`nvrtc_path.begin_build`) and keeps it until the next build, so a choice changed while a
build runs never splits that build, or its memo key, between the two compilers. Any other compile (the
CLI, the engines) uses nvcc unless `nvrtc_path.using` names a choice.

## Which sources are eligible

`nvrtc_path.plan` decides, and the reason it gives is what `auto` records and `nvrtc` refuses with.
Every choice refuses each kind below except the one marked "`auto` only". That one exists only so
that `auto` never changes a build's result, so a forced `nvrtc` builds such a source as NVRTC
builds it.

- It includes a file: any `#include`, `#include_next`, `#import` or `#embed`, in any spelling the
  preprocessor accepts, even inside `#if 0` (`include_guard.directives`). A source of more than one
  file includes the others, so this also covers multi-file sources.
- It probes for a file (`__has_include`, `__has_embed`), even through a macro alias.
- It has host code: `main()`, a `<<<...>>>` launch or a CUDA runtime call.
- It uses GNU's `__typeof__`, which NVRTC lacks.
- (`auto` only) It would compile differently under the two compilers:
  - its code, or a `-D` value, names a predefined macro whose meaning differs between them. The
    names are in `studio/kernelscope/src/lineinfo_split/macro_gap.json`, written by
    `studio/kernelscope/scripts/gen_macro_gap.py` (the file records the toolkit it was generated
    with, and a new toolkit needs the script run again). In the shipped table 2,387 only nvcc's device pass defines (through the glibc and CUDA headers that
    `cuda_runtime.h` brings in), such as `M_PI`, `INT_MAX` and `__GNUC__`. 12 both define but
    spell differently, such as `NULL` (`__null` against `0`). 365 only NVRTC defines, such as
    `NV_IS_DEVICE` and `va_start`. With a `-std=` flag the `__cpp_*` feature macros count too;
  - a conditional reaches, through the file's own macros, a reserved name (`__x`, `_X`) that
    `nvrtc_path._BOTH_DEFINE` does not list, so another host's glibc stays covered;
  - it pastes tokens (`##` or `%:%:`), whose results no check can see;
  - an anonymous namespace, whose kernels nvcc mangles with a hash of the file and NVRTC with
    zeros, written directly or through a macro or a `-D` value that says `namespace`.
  - it calls a function that a header nvcc's device pass reads defines: a CUDA header's, such as
    `__shfl_down_sync`, `atomicAdd` or `__ldg`, or a `<cmath>` overload the CUDA headers name, such
    as `sqrt` or `exp` on a float (the names under `header_functions` in the same file). nvcc's
    line table names such a function's inlined code at its header line, called from the user's
    line, and ktime names that row's producer as inlined from the header at the call site.
    NVRTC's builtin headers carry no line table, so it names the user's line alone. A
    call is the name followed by `(`; a variable, member or type of that name does not count, but
    a name in a macro body or a `-D` value does;

  After a compile, `auto` also uses nvcc when NVRTC warns that it ignored an attribute it does
  not know (`#1097-D`, for example `[[gnu::noinline]]`), because nvcc honours that attribute.
- A flag has no NVRTC spelling (`--expt-relaxed-constexpr`, `-G`, `-rdc`, `-Xcompiler`, and so on),
  a ptxas option names a file, or `NVCC_PREPEND_FLAGS` or `NVCC_APPEND_FLAGS` is set.

Include paths and nvcc's host `-O` level are dropped, because an eligible source reads no file and
the device code does not depend on the host level.

The check is one scan of the text (`include_guard.scan`, shared with the serve's include guard),
one pass collecting its words, and an exact pattern only for a word that is there. It takes
about 0.1 ms for a saxpy and about 3 ms for a 25 KB kernel, and a build
that checks the same text again (its PTX, a retry) gets the answer from memory in about 0.02 ms.
A build with
the choice `nvcc` skips the check. Tools that need nvcc's own mechanics (the SASS trace's `--keep`
compile, the ktime probe's `-include`) compile inside `nvrtc_path.derived()`, so a kernel set to
`nvrtc` falls back to nvcc there instead of refusing. For a source that only a forced `nvrtc`
takes (one that `auto` leaves to nvcc), those tools therefore describe nvcc's build of it.

Inline SASS rewrites a kernel's `__sass__` blocks into code that uses `__typeof__`, so a kernel
with `__sass__` blocks builds with nvcc under `auto` and is refused under `nvrtc`. The inline SASS
op's own compiles run inside `nvrtc_path.derived()`, which reads `nvrtc` as `auto`, so a patch
never fails on the choice. Spelling that rewrite with `__remove_reference_t(decltype(v))`, which
both compilers take, would let these kernels use NVRTC too, but it changes the inline SASS goldens.

## The warm server

`kerneltools.nvrtc_compile` runs the server. Its parent loads NVRTC once, warms it for the serve's
arch, and then only waits on a Unix socket. On a host with a CUDA driver it only loads NVRTC and
compiles nothing, because NVRTC's first compile opens the driver and calls `cuInit`, which starts
a driver thread, and a process with a second thread cannot fork safely. The ready line's
`warm_up` says which warm-up ran. A jailed child cannot read the driver, so its compile skips
NVRTC's driver cache. An unjailed child, which a server has only with the jail off
(`KBOX_NVRTC_INCLUDE_JAIL=off`) or on Modal (`MODAL_TASK_ID` set), opens the driver and calls
`cuInit` itself, so the driver's thread starts in that child. That is safe, because the child
forks nothing and exits after its one compile. Each request forks a child that sets memory, CPU and
core-dump limits, Landlocks itself so it can read no file at all, compiles once, replies and exits.
A source that slipped past the include check therefore still reads nothing. The parent never reads
a request, and each child accepts only options that name no file.

The serve shares one server across its lane workers. The serve starts it at boot without loading
any CUDA library itself, and every worker connects to the same socket. The socket lives in a
private 0700 directory (`$XDG_RUNTIME_DIR` or `/tmp`, under `kt-nvrtc-<uid>`), and its name covers
the interpreter, the server's code, the jail mode and the NVRTC environment, so a caller never
reaches a server that compiles differently. The server exits with the process that started it, or
after 30 minutes idle. A person's serve may not make a Unix socket at all, so the server it
starts before its file layers (`nvrtc_compile.start_ahead`) takes connections over a socket pair
channel instead, which every process the serve forks later keeps, and keeps only its lock and ready
line in the person's own directory. Warm, it holds about 121 MB resident, of which 32 MB is its own and 90 MB is
the NVRTC library's shared pages (84 MB proportional set size, measured on a Linux host).

The build memo keys on the compiler, and for NVRTC on the server's code identity and the NVRTC
library's path, version, size and modification time, so a memo hit never replays the other
compiler's build.

A request that keeps nothing (`rsi_core.serve_mode.keep_nothing`, such as a visitor's compile-only
build, [VISITOR_PREVIEW.md](VISITOR_PREVIEW.md)) starts no server, because a server outlives the
request, but it compiles through one that is already running: the channel its process holds, or the
server the serve started. With none running, `auto` uses nvcc and `nvrtc` refuses
(`kerneltools.nvrtc_compile.server` says why), unless an in-process compiler is installed with
`nvrtc_path.set_in_process_compiler`.

`KSCOPE_NVRTC=off` turns the path off for a serve, so `auto` always uses nvcc.

## Measured

On a busy Linux host with no GPU, a page build of a small kernel (posted to `/api/recompile`, then
`/api/recompile_upgrade`, with a fresh comment each time so the memo misses) took about 0.34 s with
NVRTC against 0.58 to 0.67 s with nvcc, and a 12 KB tutorial kernel took 0.42 s against 0.80 s. Most
of nvcc's time is `cicc` and the preprocessor. On the NVRTC side the source split's collection
takes about as long as NVRTC itself, so a kernel with a large split saves less.

A sweep compiled every eligible `.cu` file of the repository's kernels, demos and examples with both
compilers at the serve's default flags (`-O3` for ptxas, fast math, line info) for sm_90a, sm_100a
and sm_120a, and compared `nvdisasm -g` output, which holds the SASS and the line table. Every
compile that succeeded under both gave identical output, and no file failed under only one compiler.
The cubins differ only in `.note.nv.tkinfo`, which records ptxas's command line, so a build's bytes
and its version id depend on the compiler, which is why the memo keys on it.

Before `auto` left callers of CUDA header functions to nvcc, a few kernels differed in their line
table: nvcc names an atomic or a shuffle at the CUDA header line that defines it, inlined at the
user's line, and NVRTC names the user's line alone, so ktime lost the "inlined from <header>"
producer naming for those kernels. A forced `nvrtc` build of such a kernel still reads that way.
