# What a posted build can read, write, run or reach

KernelScope compiles source that a person posts, against the CUDA toolkit and a few shipped header libraries, and
shows library headers in the source stack. This note lists every way that posted source, a build option or a file a
person hands over could make a build read a file, write a file, run a program or reach the network. For each one it
says what stops it, where in the code that stop lives, and what is still open. The rules described here are built
and enforced on every serve. Paths are under `studio/kernelscope/src/lineinfo_split/` unless they say otherwise.

The bar the design holds itself to is that no person can read another person's files or the host's private files,
and no person can run a program of their own choosing. Each gap that falls short of that bar is named in the section
"Known gaps" at the end.

## Threat model

The attacker is a person who may post a build. They control the text of every file they post, the build options in
the request (`nvcc_flags`, `defines`, file names, `include_dirs`, `project_root`), any workspace pack they import, and
the text of any project document they save. They do not control the environment, the toolkit, the shipped libraries
or the server's own paths.

The channels they could use are these.

- The preprocessor opens files. An `#include`, `__has_include`, `#embed` or `#pragma GCC dependency` can name any
  path, and a compile error can quote the text it read.
- A line marker (`#line N "path"` or the GNU form `# N "path"`) makes the line table cite any path, so a serve that
  lists, sizes or hashes the files a cubin cites would touch that path.
- nvcc runs cicc, ptxas and the host compiler through `/bin/sh`, with file names and some flag values pasted into
  the command line, so a name holding `$(...)` or a backquote would run a command.
- nvcc flags can name files and programs (`-I`, `-include`, `@file`, `-ccbin`, `-Xcompiler`, `-fplugin`).
- A cache that the serve loads back with `pickle` would run code if someone planted it.
- A compiler, once running, could open any file or socket its Unix account can.

How far each channel reaches depends on how the serve is deployed.

| Deployment | Tool sandbox | The serve process itself |
|---|---|---|
| A private loopback serve (one owner and their agents) | off unless `KSCOPE_TOOL_SANDBOX=1` | runs as the owner's Unix account |
| A public serve (`KSCOPE_PUBLIC=1`, or bound beyond loopback) | always on, and the serve refuses to start if told to turn it off | runs as its account |
| A person's serve under personal retention (`--retention personal`) | always on (`serve/personal_backend.py` calls `toolbox.enable_local` unconditionally) | inside a read jail, a write jail, a TCP port rule and a system call filter (section 6) |
| The hosted studio on Modal (a single-use container per studio) | off, because the serve binds loopback and is not marked public (`studio/cloud/_app_serves.py`) | the container |

`serve/startup.py:tool_sandbox_choice` makes the sandbox decision. Any `KSCOPE_TOOL_SANDBOX` value other than `0`,
`off`, `no`, empty or `auto` counts as on, so a typo fails closed. A public serve, and every serve under personal
retention, also refuses the `arbitrary` flag policy at start (`serve/server.py`, with the code
`personal_nvcc_flags_arbitrary` for the personal case).

Two terms recur below. *Sandboxed reach* is what a tool may read under the tool sandbox: the toolkit and toolchain
directories, the shipped library trees, `/usr/include`, `/usr/lib`, `/usr/lib64`, `/usr/libexec`, `/usr/bin`, `/bin`,
`/lib`, `/lib64`, `/etc/ld.so.cache`, `/etc/alternatives`, the shipped probe headers and the op's own kernel
directory. These are public system files, not any person's. *Unsandboxed reach* is every file the serve's Unix
account can read, which is what a tool reaches on a serve with the sandbox off.

## 1. The include guard

`include_guard.py:refusal` scans every posted text before any tool reads it, and refuses with code `include_escapes`
any directive that would make the preprocessor read a file outside the posted tree. It refuses:

- `#embed` and `__has_embed`, always, because they read a file's bytes into the build;
- a computed include (`#include MACRO`), because there is no literal name to check;
- an `#include`, `#include_next`, `#import` or `__has_include()` whose name is absolute or climbs out of the tree.
  A quoted name is resolved as nvcc searches, first beside the including file and then in each include directory,
  because a name that is in the tree beside the file can still fall through to a shallower include directory and
  escape there. An `#include_next`, or a name no base finds, goes on into the toolkit's directories, so it is judged
  by its name alone;
- the words `GCC dependency` as two tokens in code, in a string or raw string (the operand of a `_Pragma`), in a
  comment that spans lines, or with a letter spelled as a universal character name (`dependency`). gcc looks the
  path up and its message tells a missing file from an unreadable or a readable one, so this pragma is an existence
  probe. No kernel needs it;
- a NUL byte, because nvcc ignores it and compiles past it while the scan cannot be trusted beyond it.

Clean relative names pass, and so do toolkit headers in angle brackets (`<cuda_fp16.h>`, `<cuda/std/cmath>`),
because every search base is inside the tree or the toolkit.

The scan reads the text the way gcc's preprocessor does. It drops a leading byte-order mark and folds CRLF and bare
CR to `\n` first, because nvcc honours a directive after a bare CR or a mark that a `\n`-based scan would miss. It
joins line splices, blanks comments and string, character and raw literals, and maps the `%:` digraph only in code.
The scan and gcc can still disagree on where a comment or literal ends, so a second reading treats every comment or
literal that spans a line end, or has no end, as code. What it finds there counts only when it could read outside
the tree. A third pass reads each line start with gcc's grammar for a directive's head, and on each `#if`, `#elif` and
`#define` line it reads every `__has_include()`, `__has_include_next()` and `__has_embed()` operand as gcc reads a
header name. So a directive written plainly is judged even where the scan misjudged a comment or a literal. A quoted
operand whose name ends in an odd run of backslashes (`"a\"`) refuses, because the scan and gcc end that name at
different places.

The guard bounds its own cost. A file path or include directory past 64 parts, 255 bytes a part or 1,024 bytes is
refused before the scan (`names.py:path_size_error`), a tree is held to 128 files (`serve/validate.py:_MAX_FILES`),
and a directive head with more than 16 comments in a row or a header name longer than 4,096 characters is refused.
The third pass finds each comment's end and each step of a line's walk by bisection, and reads each operand once,
so a run of unclosed `__has_include(<` cannot make it quadratic.

It does not see an operator that a macro spells or pastes together, or a trigraph (`??=` for the hash, which gcc
reads only under `-std=c++14` or older). Those reach only the existence of a path (see "Known gaps").

### Where the guard runs

A text the compiler reads but the guard never saw would bypass every rule above, so the guard runs on each of them.

| Text | Where |
|---|---|
| a single-file build's `source` | `serve/recompile_prepare.py:_stage_single_file` |
| a posted tree (`files`), before the unroll parse opens its includes in the serve's own process | `serve/recompile_prepare.py:_stage_tree` |
| the same tree again, just before it is written | `serve/validate.py:_materialize_files` |
| the text after the retired-marker undo and the forced-unroll transform | `serve/unroll_view.py:_guard`, called from `apply_unroll1_files` |
| every file the inline SASS pre-pass wrote, judged against the whole posted tree | `serve/recompile_prepare.py:_prepass` |
| a project save and each of a project's side compiles | `serve/project2_store.py` |
| KernelScope's NVRTC path, which takes only a source with no include at all | `nvrtc_path.py`, through `include_guard.scan` |
| a visitor's compile-only build, under stricter rules (only toolkit headers in `<...>`, no line marker, 8 MiB at most) | `serve/guest_build.py` |

The guard runs on the output of each rewrite rather than relying on a review of the rewrite code, because the undo
of a retired marker was once shown to turn a comment into a live `#include`.

## 2. Build options

| Option | The risk | What stops it |
|---|---|---|
| `nvcc_flags` | a flag that names a file or program (`-I`, `-isystem`, `-include`, `@file`, `-Xcompiler`, `-Xptxas`, `-ccbin`, `-fplugin`, a precompiled header) | The default `safe` policy admits only the code-generation flags in `serve/nvcc_policy.py:SAFE_FLAG_SPECS`, `-O0` to `-O3` and `-maxrregcount=1..255`. Even the `arbitrary` policy keeps the input, output and compile mode server-owned (`validate_flags`). A stored flag list is checked again where it is read, ktime's probe build included (`serve/ktime_probe_op.py`). |
| `defines` | smuggle a flag, directive, path or shell word in a value | A name is an identifier that is not reserved (no `__`, `_` plus a capital, `CUDA` or `NV` prefix, or C++ keyword). A value is an integer or float literal, `true`, `false`, or one identifier, at most 64 characters, with no blank, quote, `#`, backslash, parenthesis, comma, `$` or backquote, and each becomes one `-D` token (`clang_setup.py:validate_defines`, `_defines_value_error`). Readers that hand a recorded define to nvcc check it again (`defines_to_flags`, `validate_define`). |
| file names and `include_dirs` | a name holding `$(...)` or a backquote would run a command in nvcc's shell lines | Each path part matches `[A-Za-z0-9._-]` (`serve/validate.py:_relpath_error`), and an include directory is a clean relative path whose real path stays in the tree (`serve/recompile_prepare.py:checked_include_dirs`). A person's serve and a public serve refuse `include_dirs`, `project_root` and `lineinfo_files` outright (`serve/page_surface.py:UNSENT_PATH_KEYS`). |
| a name that reached the disk some other way | the same shell risk | The last gate, `nvtools_compile.py:nvcc_argv_refusal`, runs on every final nvcc command line. No argument may hold `$`, a backquote, a double quote, a backslash or a line end (`names.py:SHELL_LIVE`), and no header-search value may hold a comma or start with `-` or `@`, because nvcc would split it or read it as an option. A comma list the person wrote (`-Ia,b`) is split into one option per folder where their flags enter a compile (`split_search_lists`), so each folder meets the gate. |
| `project_root` (single-file form) | make the build search an ancestor directory | `_confined_project_root` accepts only a directory inside the workdir that holds the kernel's source, checks confinement before existence so an outside path never reveals whether it exists, and pins the resolved path. It is never an embed root (section 7). |
| a library | make the compiler search a directory the person names | A request names no library, path or URL. Every compile searches the trees the deployment laid down, pinned by commit and tree sha256 in `libraries.json` (`libraries.py:system_flags`, which adds only trees that still hash right). |
| the environment (`NVCC_APPEND_FLAGS`, `CPATH`) | add flags or search directories | A request cannot set the environment, and a tool runs with an allowlisted one (`nvtools_compile.py:_tool_env`). A person's serve also starts with an environment of its own ([PERSONAL_ENV.md](PERSONAL_ENV.md)). |

## 3. Files and paths a person hands over

**A posted tree.** Each path is plain and within the size caps above. The writer (`serve/validate.py:_materialize_files`)
removes a link on the staging path, refuses a linked parent directory, makes the tree hold exactly the posted files
(`_sync_tree` removes stray links) and writes with `O_NOFOLLOW`.

**A project document.** A target's `include_dirs` must be `["."]`, and a target takes no defines yet
(`serve/project2_store.py:_target_error`). The include guard runs at save and at each side compile.

**A workspace pack (`store_import`).** The pack reader (`items/pack.py`) lays members only under `work/<kernel>/` and
`data/`, with each name at most 128 parts, 255 bytes a part and 4,096 bytes, and no name holding a `SHELL_LIVE`
character. It never lays a cache a build reads back, so a planted pickle in a pack is dropped. Before anything is
laid, `serve/store_ops.py:_vet_pack` holds everything the pack hands to a later compile to the check a build or save
would give it:

- a picker row's `source`, which `serve/patches.py:_find_source` compiles from, must lie inside the kernel's own work
  directory, and one outside is repointed at the matching laid file or dropped;
- a version's `build.include_dirs` must pass `checked_include_dirs`;
- a version's `build.defines` must be a list of strings, each of which passes `defines_to_flags`;
- a project@2 document must pass `validate_project2` under the serve's flag policy.

A posted import also runs `_vet_artifacts`, which refuses an artifact whose lines, columns, offsets or row indexes are
not whole numbers (`artifact_view.bad_number`), because the page and every share link draw them. It decodes no single
artifact past 256 MiB, and refuses a pack whose artifacts decode to more than 32 times their stored size plus
256 MiB. A pack may still lay scripts, stylesheets and pages, so the serve sends those from `/data/`, `/reports/` and
`/data/projects/` only as downloads (`serve/csp.py:download_only`). A public serve refuses `store_import` altogether
(`serve/page_surface.py:PUBLIC_ONLY_FORBIDDEN_OPS`).

**A path in a request body** (an H5 `path`, `import_binary`'s `path`, comparison files, `suite_dir`, `capture_file`).
A person's serve confines each such key (`serve/page_surface.py:personal_paths_refusal`, called from
`serve/dispatch.py`), and a public serve answers only the keys its own page sends (`page_surface.refusal`). On a
private loopback serve these are the owner's own paths by design.

## 4. What a tool can do once it runs

The tool sandbox is the launcher `toolbox.c`, driven by `toolbox.py`. `toolbox.enable_local` hooks
`subprocess.Popen`, so every program an op starts runs under Landlock and a seccomp filter, except our own programs
(the interpreter, the Rust `sass` engine and `cuda-edit`, listed by `toolbox._trusted_set`), which pass the sandbox on
to the tools they start. In a shared serve, `toolbox.op_scope` narrows each op's tools to the one kernel it is about.

| Capability | What the sandbox allows |
|---|---|
| read a file | sandboxed reach only (`toolbox.base_read_roots`: the toolkit and toolchain roots from `serve/tool_roots.py`, `toolbox.SYSTEM_READ` and `REPO_HEADER_DIRS`), plus the op's kernel directory. Each shipped library tree is granted whole, never the directory above it. |
| write a file | the op's kernel directory and its own temp directory, without the right to execute |
| run a program | only one under the read roots, so never a file a tool wrote. Mapping a written file as code would need a plugin or loader flag, which the safe policy refuses. |
| change a file's mode, owner, ACL or extended attributes | these calls do nothing and return 0, and tools run with umask 077, so no tool can open a directory the serve relies on to other users |
| open a socket | refused for every family. Landlock governs only a TCP socket's bind and connect, so the filter refuses `socket()` itself, which also closes UDP, raw IP, SCTP, MPTCP, UNIX path sockets, netlink, vsock and a `listen()` on an unbound TCP socket. Only a UNIX stream or seqpacket `socketpair()` stays, because its two ends are tied to each other. |
| io_uring, or a system call of another ABI | refused |

A default ACL on the serve's work directory decides new files' permissions there in place of the umask. That is the
operator's choice, so the serve does not refuse it, but it warns at start when such an ACL grants anyone but its owner
access (`serve/startup.py:default_acl_warnings`, `toolbox.default_acl_warning`).

## 5. Compiler messages

A failed build returns the compiler's messages to the person who posted it
(`serve/recompile_persist.py:artifact_or_error`), so a message that quotes a file's text is a read channel. Two such
quotes existed and both are turned off.

- **gcc's quoted line.** A posted `#line 1 "<file>"` followed by `#error x` made gcc print the line it pointed at,
  read from `<file>`, and repeating the pair walked the whole file. Every nvcc command line that reads posted source
  therefore ends with `-Xcompiler -fno-diagnostics-show-caret` (`nvtools_compile.py:GCC_NO_QUOTED_LINE`, added by
  `server_flags` after the person's own flags so it wins). KernelBox's climb compile
  (`studio/kernelbox/python/kernelbox/climb/build.py:Toolchain.compile_cu`) passes it too.
- **The front end's quoted line.** cudafe++ and NVRTC print the line of the text they compiled under each error, and
  that text includes every header, so an error inside a toolkit header quoted the header. Every compile of a person's
  text therefore also carries `--brief-diagnostics=true` (`NO_QUOTED_LINE`): nvcc builds through `server_flags`,
  KernelScope's NVRTC builds through `nvrtc_path._options`, climb's compile, and KernelBox's NVRTC compiles of a
  `kernel_source` (`studio/kernelbox/python/kernelbox/nvrtc.py:_request`).

Because the person still wants to see where their error is, the serve puts one line back under each message itself
(`requote.py`). It does so on three routes: a build's reply (`recompile_persist.artifact_or_error`), the compile
advisor (`serve/compile_advisor.py`) and the preprocessed view's refusal (`serve/preprocess_ops.py`). A line comes
from one of two places only. A person's own file gives the line from their own posted text. A library header gives
its line through `library_sources.read_at`, which opens it below its root without following links, and a root the
reader may not see (section 7) gives one line naming the file and saying why its text is not shown. Any other file,
such as one a `#line` names, is never opened. The other routes that return compiler text (the trace ops, inline SASS,
ktime's probe build, climb's build gate) carry the flags and show messages with no line under them.

Under the `arbitrary` flag policy a person could ask gcc for another diagnostic format that prints the line. That
policy is an operator's opt-in, refused on public and personal serves, and is not a confinement boundary.

## 6. A person's serve process

Under personal retention each person gets a serve process of their own, all of them running as one shared Unix user.
These layers hold even if the serve's own code is made to open something by mistake (`serve/personal_backend.py`).
[PERSONAL_JAIL.md](PERSONAL_JAIL.md) is the full table of this jail.

| Layer | What it allows |
|---|---|
| read jail (`confine_reads`, roots from `public_reads`) | `tool_roots.PUBLIC_READ_PATHS` (`/usr`, `/bin`, `/sbin`, `/lib`, `/lib32`, `/lib64` and a few files under `/etc`), the release tree, interpreter, toolkit, toolchain and Nsight Compute (`default_ro_binds`), the scheduler data, the shipped library trees, the person's own home and `/proc/self`. A root that is the filesystem root, the home directory or a folder above it, or a secret is refused by name and the front does not start. |
| write jail (`toolbox.confine_workspace`) | the person's own data and work directories, their tool scratch and their home |
| reach (`confine_reach`) | no TCP bind at all, and TCP connect only to the ports `kernelbox_reach` lists, which include the resolver's port 53 when a KernelBox host is a name. Landlock names a port, not a host, so a KernelBox on port 443 lets the serve reach any host's port 443, but no loopback port of the front or of another person's serve. Signals and abstract sockets reach only the serve's own processes. |
| system call filter (`syscall_filter`) | refuses every socket but a TCP socket of the two internet families, `listen()`, a `socketpair()` that is not a UNIX stream or seqpacket pair, `MSG_FASTOPEN`, new namespaces, the keyring, BPF, tracing, io_uring and calls of another ABI. Name lookups go over TCP (`RES_OPTIONS=use-vc`). |

A personal front refuses to start below Landlock ABI 6 or on any architecture but x86-64
(`serve/landlock_probe.py:personal_refusal`), because the port rules need ABI 4, the signal and abstract-socket scopes
need ABI 6, and the filter knows only x86-64 system call numbers.

Landlock does not govern a directory listing or a `stat`, so a person's serve can see, for every process of the shared
Unix user, its start time, thread ids and descriptor numbers under `/proc`, but never their content.

## 7. The route that hands the page a header's text

`POST /api/library_source {name, path}` (`serve/library_ops.py:_op_library_source`) returns the text of a library
header for the source stack and Go to Definition. The request names a kernel and a label such as
`cub/block/block_scan.cuh`, never a path on the host.

- A label is served only if the kernel's current artifact lists it in `library_files_index`, or if the build of the
  version on screen recorded reading it under a root other than `host` (`library_sources.deps_of`, kept in
  `<workdir>/<kernel>/.library_deps/rows.json.gz`, which holds labels, root names and hashes and never leaves the
  serve).
- The index is made at build time (`pipeline_rows._collect_library_files`). An entry is readable only when the line
  table cites it, the build's own dependency scan read it, it lies under a library root and it is a regular file of
  at most 2,000,000 bytes. The entry records its size and sha256.
- The read (`library_sources.read`) opens the label below the root's directories one path part at a time, follows no
  link, allows at most 2 MiB, and returns the text only when its sha256 matches the recorded one.
- A line marker can make the line table cite any path, so the dependency list alone does not bound what a build
  touches. The *embed roots* do (`serve/recompile_prepare.py:_embed_roots`): a serve opens, sizes and hashes a cited
  file only under the library header directories, the shipped probe headers or the kernel's own directory. They are
  deliberately narrower than sandboxed reach, because `/usr/lib` and `/usr/bin` hold no header, and a `#line` naming a
  file there once got that file's text back in the artifact.

The library roots (`library_sources.roots`) are each shipped library's include directories, the toolkit's `cccl`
directory, the rest of the toolkit's include directories (`toolkit`), and the host's header directories (`host`:
`/usr/include`, `/usr/local/include`, gcc's own include directories, whose labels begin `gcc/`, and the C library's).

Two settings govern the route. `library_depth` is a person's own (`serve/handler_api.py:PERSONAL_KEYS`): off, a
build keeps only frames in the person's own files and the op refuses. `library_text_owner_only` is the serve's, and
on a person's serve only an admin may change it. It lists roots whose text only the studio's owner reads, while a
frame's file, line and function still show to everyone. Its default is `["toolkit"]`
(`library_sources.OWNER_ONLY_DEFAULT`), because every toolkit header carries NVIDIA's notice that "reproduction or
disclosure of the Licensed Deliverables to any third party without the express written consent of NVIDIA is
prohibited". CCCL (BSD-3 and Apache-2.0), CUTLASS (BSD-3-Clause) and the host's GPL and LGPL headers are shown to
everyone. Where a toolkit header's text would appear, the page says "NVIDIA's licence does not allow showing this
file." (`library_sources.owner_only_reason`).

The rule applies to a reader in a person's workspace (`library_sources.hidden_from`, which is empty unless
`cfg.private_workspace` is set). There it covers the header op, `library_symbol` (which names no hidden header), the
quoted lines of compiler messages (section 5), and the preprocessed view, where `trace_scan._hide_regions` replaces
each run of lines the markers attribute to a hidden file with one note line naming it.

## 8. Caches and stored records

The build memo, the dependency record, the dependency scan's cache and the run's unit text each name the toolchain and
each shipped library with its commit (`libraries.identity`), and the memo hashes every dependency, so no build is
answered from one made with other headers.

Every pickled cache a person or a pack could plant is read through `core/rsi_core/plain_pickle.py`, which builds only
plain data and the classes its table names: the pipeline memo (`pipeline.py`), the product memo
(`serve/pipe_memo.py`), ktime's memo and pristine cache (`ktime/memo.py:RestrictedUnpickler`,
`ktime/pristine_cache.py`) and the scheduler waiver (`studio/kerneltools/python/kerneltools/sassedit/sched_waiver.py`).
In a serve, ktime's memos sit in `<workdir>/.serve-memos/<kernel>/` (mode 0700), outside the kernel's own directory
that the kernel's tools may write (`product_cache.py:pickle_memo_dir`). A pack import lays no cache at all.

## 9. Running code

- **Python launch plans** run code on the serve, so they run only for the local human on a loopback connection
  (`serve/providers.py:principal_refusal`), and agents are refused. A person's serve never names that principal
  (`serve/people_store.py:person_actor`), a public serve forbids `plan_trust`, and the hosted Modal studio drops
  `KSCOPE_LOCAL_ACTOR` so only its authenticated front door supplies principals (`studio/cloud/_app_serves.py`).
- **A GPU run** executes the built cubin's device code on a GPU behind KernelBox, whose confinement of that run is
  outside this note.
- **Our own programs** (the interpreter, `sass`, `cuda-edit`) run outside the tool sandbox and parse posted text such
  as SASS edits. On a person's serve they run inside its read and write jails. In a visitor's build worker,
  `cuda-edit` runs sandboxed too, because it parses a cubin a stranger's source made.
- **NVRTC compiles of posted text** run in a child that jails itself before compiling
  (`studio/kerneltools/python/kerneltools/include_jail.py:compile_jailed`, and the warm server in `nvrtc_compile.py`).
  KernelBox's `kernel_source` compile reads only the toolkit's include directories, through Landlock, or through a
  static read-only chroot and an unprivileged user where the host has no Landlock, as in container images. Each compile
  gets no core file, is not dumpable, and is limited to 600 CPU seconds and 8 GiB of address space beyond what the
  loaded NVRTC holds (`nvrtc_compile.py:limit_compile`, `cap_address_space`), and it can make no socket or io_uring
  instance. `KBOX_NVRTC_INCLUDE_JAIL=off` turns the jail off, which an operator must choose explicitly.

## Known gaps

| Gap | Reach | Why it stays |
|---|---|---|
| Whether a path exists, through an operator the guard cannot see: a pasted name (`CAT(__has_,include)("/p")`), `#define H __has_include` followed by `#if H("/p")`, a `defines` value of `__has_include` (a legal identifier), or `_Pragma` and `GCC dependency` pasted together by a macro | existence of one guessed path at a time, never its content. With the sandbox off, any path; on a person's serve, Landlock answers "Permission denied" for another person's file where a missing path gives "No such file" | Landlock does not hide a lookup, so the sandbox cannot close it. A private mount namespace for tool children would. |
| The source files a pack import lays down, or an older saved version restores, never pass the include guard, and ops that compile the tree from disk, such as the preprocessed view, run no guard of their own | sandboxed reach on a person's serve; unsandboxed reach on a private loopback serve or in the Modal studio; none on a public serve, which refuses `store_import` | A rebuild is safe because it goes back through the guard. Everything else a pack carries to a compile is checked (section 3). |
| A toolkit header's text reaches people other than the studio's owner | on every serve that is not a person's serve, through the header op, the preprocessed view and compiler messages. On a person's serve, the text of an `#error`, `#warning` or failed `static_assert` inside a toolkit header, and a toolkit macro expanded in the person's own lines, still show | The owner-only rule is applied only to readers in a person's workspace (section 7). |
| The header op takes a header's root from the artifact, which a pack import could forge | on a host whose toolkit headers also lie under a root that is not owner-only (a distribution's toolkit in `/usr/include`), a person could read a toolkit header under that other root | Not reachable on a host with the toolkit in its own directory. |
| A single-file `project_root` lets one kernel include another kernel's files in the workdir | private loopback serves only; a person's serve and a public serve refuse the key | On a private serve every kernel belongs to the same owner. |
| The `arbitrary` flag policy | anything nvcc can do | An operator's opt-in, refused at start on public and personal serves. |

A few of these rules have tests in the public tree, in
[extra-tests/security/test_inputs.py](../../extra-tests/security/test_inputs.py): the plain pickle reader, the
default flag policy, escaping includes and define values.
