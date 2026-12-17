# Cache identity: every key from what the computation read

Status: built and in use. This note explains how a cache in CUDA Explorer decides that a stored value
still answers a request: what goes into the key, what is recorded beside the value, and what makes an
entry stop being served. The shared machinery is `rsi_core.identity`
([core/rsi_core/identity.py](../../core/rsi_core/identity.py)), with the import watch in
[core/rsi_core/_import_watch.py](../../core/rsi_core/_import_watch.py). The caches that use it live in
KernelBox (`studio/kernelbox/python/kernelbox/nvrtc.py`), KernelScope
(`studio/kernelscope/src/lineinfo_split/code_identity.py` and the memos that call it), kerneltools and the
sass-isa tools and scheduler. Read it before you add a cache to any of them.

## 1. The rule

A hand-written description of a computation's inputs drifts from what the code actually reads: a list
of modules, a list of headers or a version constant that someone must remember to bump. A test cannot
close that gap, because a test checks only the inputs its author thought of. So a cache entry holds
three things, and nobody lists inputs by hand.

1. **A key** over what the caller sent: source text, arguments, flags, the content of the files it
   names, and the tool that will run.
2. **A read set**, which records what the computation found it needed while it ran. That is every file
   it read, with the file's stat and content digest, and every place where a lookup searched and found
   nothing, because a file created there later would be found first.
3. **The value.**

A lookup finds the entry by its key and serves it only while every file in the read set still holds the
same bytes, every empty place is still empty, and (for a value Python computed) the code that made it is
the code that would make it now. A computation that cannot say what it read stores nothing. That covers
an include the scan cannot follow, a file that changed while the computation ran, and a process whose
code identity is unknown. A failure is never stored.

A memory-only cache still needs a read set for the data files it read, but it needs no code identity,
because code cannot change under a running process. Where that could happen it is refused instead:
`sass-isa/tools/stall/sass_rw.py:resources_for` raises `ClassifierChangedError` and asks for a restart
when the classifier's code on disk is not the code the process imported.

An external tool's output needs no Python code identity when its key holds the tool and its exact input
(argv or options), because the Python code then only decides what to hand the tool. That keeps a Python
edit from recompiling everything. Python that post-processes a tool's output is a computation of its own
and does take code identity.

## 2. The pieces of `rsi_core.identity`

They live in `rsi_core` because every unit may import it, and sass-isa may import nothing else.

**File digests, `digest(path)` and `stat_digest(path)`.** A file's content sha256, memoized in memory by
the file's (dev, ino) and checked against its full stat (dev, ino, size, mtime_ns, ctime_ns). It is also
memoized on disk, one small JSON file per directory under `$RSI_IDENTITY_DIR/digests/` (default
`$XDG_CACHE_HOME/rsi_identity`, or `.cache/rsi_identity` in the home directory; `off` disables it). A
digest whose file changed within `RACY_NS` (100 ms) of the moment its hash began is not memoized, because
a file-system timestamp comes from a coarse clock and a second write in the same tick could keep the same
stat with other bytes. A writer merges into what is on disk and replaces the file whole without an
fsync, since the memo is only a speed-up and losing it only costs hashing again. `batched()` lets a walk
over many files write the memo once at the end, and `stat_digests(paths)` hashes many at once.

**`Reads`, the read set.** Files with the stat and digest they had, the places that must stay without a
file, and the working directory a bare name resolved against. `Reads.of(paths, absent, started_ns=...)`
returns None when a file, or a symlink on the way to it, changed within `RACY_NS` before the computation
started or at any time since, because the bytes hashed now may then not be the bytes it read.
`settled()` is the stat-only check right after a computation, `settle_later()` runs that check off the
computation's path (the first use of the set waits for it), and `current()` is the check on a hit. It
costs one stat per file while nothing changed. A file with a new stat but the same bytes (a touch) still
passes, and its stat is updated.

**`reading()` and `note(path)`.** A `reading()` block collects what the computations inside it read. A
loader calls `note(path)` on every use, a memo hit included, and the note reaches every block open in the
process from any thread, so work handed to a thread pool is covered. A block may also see another block's
reads, which costs a miss at most. `note_absent`, `note_reads` and `unknown` record an empty place, a whole
read set and a read that cannot be named. `reading_open()` says whether any block is open, so a memo
whose hits cannot note what their answers read computes them instead while one is
(`sass-isa/tools/stall/floor_memo.py`).

**`tool(path, companions)`, a binary's identity.** A sha256 over the content digests of an executable or
library and the files it runs or loads with it (a driver's sub-tools, NVRTC's builtins library). The
process chooses which binary runs, so a tool belongs in the key, not in the read set: a read set over the
old path would stay current while the process ran another. A tool's digest is memoized on disk even for
a request that keeps nothing, because a toolchain file is not the request's.

**`code()`, the identity of the Python code this process loaded.** Section 3 describes it.

**`Store(root, code=True)`, a persisted cache.** Entries live at `<root>/<sha256(key)>/<code sha>.json`,
up to four per key, so processes with different code do not overwrite each other's. `get(key)` and
`entry(key)` serve an entry only while its read set is current and its code holds for this process.
`put(key, reads, value)` writes atomically and stores nothing when the reads or the code are unknown, or
for a request that keeps nothing (`rsi_core.serve_mode.keep_nothing`). A read set still being checked is
written once its check passes. `code=False` is for a value that is a pure function of its key and read
set, such as a compiler's output keyed on the compiler, its options and its input. When a child process
computed the value, the parent passes the child's reported code as `made_by`, so the entry names the code
that ran (a child whose code is unknown reports none, and nothing is stored).

**`CodeMaps(root)`** keeps code maps for a cache that stores its entries its own way. `save(code)` writes
the map under its sha and returns the sha for the entry to record, and `holds(sha)` says whether that
code is the code this process would run. An entry never keys on the sha itself, because two processes
with the same code may have loaded different modules.

**Retention, `mark_used(path)` and `sweep(root)`.** A hit moves its file's mtime once it is over an hour
old, so the mtime says to the hour when a lookup last used the file. A put sweeps its store at most once a
day per root. The sweep deletes every file unused for `max_age_s` (30 days by default) before the previous
sweep, then the least recently used files past an optional `max_bytes` of disk blocks, then the
directories left empty. A root's first sweep only starts its clock, so a store nobody ran for months keeps
everything. A file used in the last hour, a `*.lock` file and the root's `_`-prefixed files (the `_swept`
stamp among them) always stay, and a file is deleted only if it is still the file the sweep looked at. The
sweep runs in a separate process that holds the stamp's lock and moves the stamp when it finishes, so a
short-lived caller cannot cut it short. Deleting only ever makes a lookup miss. A cache that keeps its own
files, such as a tool journal, marks each hit with `mark_used` and calls `sweep` on its root after a write.

**Purge, `Store.put(..., tags=[...])`, `Store.purge(tag)` and `forget_paths(paths)`.** A tag names what an
entry was made from, such as the sha256 of a source's bytes or of the binary it made. The store keeps
`_tags/<tag>/<key>` markers, and a purge deletes every entry that carries the tag while leaving other
entries of the same key. A marker whose entry could not be deleted, or that a put wrote meanwhile, stays,
so a later purge finds it. That is how a user's deleted kernel leaves no cached compile behind. A purge
cannot stop a compile still running, so a caller purges once nothing builds that kernel. `forget_paths`
drops files from the digest memo at once.

## 3. Code identity

`code()` maps each loaded module's name to the identity of the file it came from, and returns None
(unknown) when that cannot be known. There is no import hook that captures bytes. Instead it relies on a
file not being able to change without moving its ctime: a module's loaded bytes are the bytes its file
holds now if the file has not changed since the process started. So a module whose file changed after the
process started makes the code unknown, which in practice happens only in a dev checkout edited under a
running process. A KernelScope serve whose code is unknown at start-up says so on stderr and names the
module (`identity.unknown_modules()`, called from `lineinfo_split/serve/startup.py`), because its caches
would otherwise show it only as slow reads.

**The process start.** It comes from `/proc/self/stat` on Linux and `proc_pidinfo` on macOS, and is never
later than the truth. A fork hook makes a forked child keep its parent's start, because it inherits
modules loaded before the fork. A child forked without an exec before `rsi_core.identity` was imported
counts from the earliest ancestor with the same command line and executable. An ancestor with another
command line ends that walk without its executable being read, because some service managers refuse that
link. An ancestor with the same command line whose executable cannot be read, or one with no command line
(a zombie), leaves the start unknown.

**Installed packages.** A module in a site-packages directory counts by that directory's identity
together with its own path below the directory and the sha256 of its bytes. The directory's identity is
built from every RECORD line (an installed file with its sha256) that stays inside the directory and is
under neither a `*.dist-info/` directory nor `__pycache__`. Console scripts and distribution metadata are
left out, so two venvs that installed the same wheels share cache entries. An editable distribution is
left out too, because its code lives in a source tree that `code()` names file by file. The identity
covers a module only while its file's bytes match the sha256 its RECORD lists, or while it is an editable
install's finder. Any other file there (unlisted, listed with no hash, or edited by hand) counts by its
own digest. The file is always hashed, because ctime cannot be trusted there: uv links each wheel file
into every venv from its cache, and each new link moves the file's ctime. Each distribution's part, each
file's answer and each RECORD hash are memoized on disk under `$RSI_IDENTITY_DIR/site/`, `site-files/` and
`site-hashes/`, so a later process parses no RECORD. A directory with an egg or a RECORD-less
distribution (a Debian package) falls back to each module's own file. Modules with no file (builtin or
frozen) count through the interpreter's identity, `sys.version` plus the executable's digest.

**Stale bytecode, and the import watch.** The import system runs a module's cached bytecode when the
header matches the source's size and mtime second, and that bytecode file can be rewritten or deleted
after the import ran it. So the first import of `rsi_core` wraps `SourceLoader.get_code`
(`_import_watch.py`) and records, per loader, whether the module was compiled from source or loaded from a
bytecode file, with that file's stat and header read from the open stream. When pytest is loaded first it
also wraps the assertion rewriter's two cache functions. A module that ran bytecode written before its
source last changed is unknown, and so is one whose bytecode was replaced before it could be compared.
Bytecode written after its source's ctime passes without a look. When the source's ctime moved past its
bytecode's without the code changing (a chmod, a hard link), the source is compiled and the code objects
compared, and that answer is kept in memory only. A reload, or any `get_code` for a module that has
already run, makes that module unknown for the rest of the process, because a reload keeps names the new
code does not set. Modules imported before the watch began have no record, so the watch notes their
bytecode files as it starts and judges them by that note. The wrap costs about 7 to 10 µs per import from
settled bytecode, measured with 500 small modules in fresh processes on a busy 24-CPU Linux box, which is
roughly 9 to 12 ms for the 1,238 modules a KernelScope serve loads.

**Scope.** `code(entry=False)` leaves out the entry script or the module run with `-m`, so a server, a
command and a pool worker that share a store share entries. That is the caller's promise that its values
do not depend on the script. `code(scope=test)` leaves out every module whose file fails the test, as if it
were not loaded, so a unit names only the code its computation can run. The loaded set is a superset of
what a computation ran, which costs extra misses after a release and never a stale hit.

**Checking another process's map.** A later process serves a stored map only while every module it names
is the same for that process: the module it loaded, or the file an import of that name would load now,
found without importing. Modules this process loaded beyond the map did not run when the value was made,
so they do not count. A map keeps each module's file (`Code.to_json`), which matters when the module is
loaded by path under a name of its own and no import finds it. Such a module is then checked at its
recorded file and at every place where one of the map's other modules would put it in this tree, because
its loader may have moved with them (a release is a hard-linked copy of the one before it). A verdict on a
map is kept in the process while the stats it rests on hold and the import system's finders are of the
same generation (`_finder_generation`), so a warm check costs a stat per file and directory and one pass
over the cached finders. The first check of a large map that names many modules this process has not
loaded is the expensive one: about 85 ms of CPU for a 747-module map read by a 155-module process, on the
same 24-CPU box. Working out a map loads nothing a map might name: identity decodes RECORDs with the
builtin `_csv` and `binascii`, and `code()` takes its map again while `sys.modules` changed under it.

## 4. Where a read set comes from

| Computation | How it learns what it read |
|---|---|
| NVRTC compile in KernelBox | the include scan below, run in a thread while NVRTC compiles |
| Inline-SASS pre-step build in another process | the same scan, run from the pre-step's work directory just before the build, and checked the same way after (`_session_compile.py`) |
| Python loaders of data files (bundle floors, schemas, law files) | `identity.note(path)` in the helper that opens the file, or a key on the file's digest (section 5) |
| Python code | `code()` |
| Tools and libraries | `identity.tool(path)`, in the key |

No compile is traced. NVRTC's `--fdevice-time-trace` names every header it processed, but it cost about
0.6 s more per compile when it was measured, so the scan reads the includes itself. It runs beside the
compile and adds no wall time while it is shorter than the compile. The scan is in
`studio/kernelbox/python/kernelbox/nvrtc.py` (`_scanned_reads`), and it finds a superset of what the
preprocessor reads.

1. Every `#include`, `#include_next` and `__has_include` in the source and in every file of the set is
   resolved on disk. Directives are read the way the preprocessor reads them: spliced lines are joined,
   comments blanked, literals skipped whole, `%:` counts as `#`, and vertical tab, form feed and carriage
   return count as spaces. The scan looks in the includer's directory, in every `-I` directory, and in the
   working directory when the compile was given a bare file name (that directory is recorded and
   rechecked). Every candidate that exists is added and scanned, not only the first one found, and
   branches the preprocessor skips are followed too. That only adds files, which costs stats, never a
   stale hit. Where no file was found, the place is recorded as one that must stay empty, a directory of
   the header's name included.
2. A header name a macro computes, such as CUTLASS's `#include CUDA_STD_HEADER(cstdint)`, is followed
   through every definition of that macro in any file of the set and in the defines the caller passes,
   until the set stops growing. The read set is unknown when the name holds a function-like macro or a
   paste, a name NVRTC's builtin header defines, a `_` name no file defines or a name in the front end's
   own form (`__X__`, `__cplusplus`), or more than 256 spellings (`_MAX_SPELLINGS`). It is also unknown
   when a condition could paste `__has_include` together. CUTLASS, cub and cuda_fp16 stay cacheable under
   these rules.
3. A file counts only if neither it nor a symlink on its way changed within 100 ms before the compile
   started or since, so the bytes it hashed are the bytes the compiler read. A file is read once under
   every name with no symlink on its way, keyed by the real path of its directory, so a header that
   includes itself as `./p.h` cannot grow a path without end. Past 256 path parts (`_MAX_PARTS`) or 20,000
   files (`_MAX_FILES`) the reads are unknown. Each file's parse is kept per process while its stat holds,
   so a later compile reparses only the files that changed.

When the compile returns, `_ReadSet.settled()` checks that every file still has the stat the scan
recorded, every empty place is still empty, and no directory the scan looked in changed since shortly
before the compile started. So an edit made and undone during the compile, a header deleted after NVRTC
read it, or a directory renamed into a search place all leave the build uncached. The check and the disk
write that depends on it run on a worker right after the build, so the compile returns as soon as NVRTC
does.

Measured on a busy 24-CPU Linux box against the code before the scan existed, the work that lands on a
compile outside NVRTC's own call is unchanged: a median under 1 ms for kernels from one header up to
CUTLASS's `cute/tensor.hpp` (543 files, 19 MB). The scan itself uses one more core during the compile,
0.1 to 0.2 s with a warm per-file memo and 0.2 s (cuda_fp16) to 1.5 s (CUTLASS) cold. The recheck on each
launch costs microseconds for a kernel with only its own headers, 3.3 ms for a cub kernel (782 files) and
3.6 ms for CUTLASS, and a disk hit in a new process costs 7 to 11 ms.

## 5. The caches and what each keys on

**KernelBox's NVRTC caches** (`nvrtc.py:_compile_to_cubin`). A memory cache, a disk `Store(code=False)`
under `$XDG_CACHE_HOME/kernelbox/nvrtc/store` (`KBOX_NVRTC_DISK_CACHE` moves or disables it) and the
session's per-launch recompile gate all serve a cubin only while its read set is current. The key is
`_request_key`: the NVRTC library that compiles, by content with its builtins library
(`kerneltools.cuda_toolchain.nvrtc_identity`, worked out once per process), the exact options, the file's
name and absolute place plus the working directory for a scrubbed name, the include jail, the function
name and the text's sha256. A value is stored under the compiler that actually ran
(`compiled_nvrtc_identity`), and a jailed compile under the NVRTC its child reports. A compiler that is not
the pinned one is refused on lookup as it would be on a compile. Each entry is tagged with its source's and
its binary's sha256, so `purge_cached` drops a deleted kernel's compiles from memory and disk, even from a
request that keeps nothing.

**The NVRTC fork server** (`kerneltools/nvrtc_compile.py`). Its socket name holds only the interpreter, the
jail mode and the environment that affects compiles. A caller reuses a running server only while
`identity.would_load` says a server started now would load the same modules from the same files with
nothing shadowing them, and every reply names the server's code and NVRTC (`made_by`), so a cache can
refuse a reply from a server replaced in between.

**KernelScope's Python-computed caches** (`lineinfo_split/code_identity.py`). The product memo, the ktime
build, attempt and SASS trace memos, the pristine cache, the kept `sass_pipe` answers and the launch memo
record the code of the process that made an entry through `code(entry=False)`, keep the map in
`<cache dir>/_code`, and check it on a hit with `code_identity.holds`. While the code is unknown such a
process keeps and serves nothing on disk.

**KernelScope's build memo** (`lineinfo_split/serve/buildmemo.py`) is the one cache that still keys on a
list of named fields (`KEY_FIELDS`), and `memo_key` refuses material that misses one or adds an unknown
one. The fields cover the posted sources by sha256, the include closure from `nvcc -M` with each header's
sha256 (`deps`, reused across an edit loop by `lineinfo_split/depscache.py`), the arch and every build
option, the toolchain by content (`nvcc`, `nvdisasm`, `clang`, the warm NVRTC's identity) and the
environment variables nvcc reads, and the package's own code as a digest of its `.py` files (`impl`).
Flags that pull in headers the key cannot see (`-I`, `-isystem`, `-include` and the like) or name a host
compiler make the build unmemoized, as does a toolchain binary that cannot be read.

**The scheduler's caches** (`sass-isa/tools/stall/`). A pool sidecar (`sched_cache.py`), a fast-load
tables entry and row_rw's answers on disk record `artifact_io.code_identity()`: every loaded module except
the other units' packages (`kernelbox`, `kerneltools`, `lineinfo_split`, `rsi_pytest`), the repo's tests
and the entry script. The scope fails safe, so a scheduler module loaded from another checkout,
`PYTHONPATH` or the user site is still named, because naming one costs a miss at most. Each keeps its maps
in a `CodeMaps` root beside its entries. Every value read from a bundle or checkout file is keyed on the
sha256 of the very bytes it was parsed from (`input_identity.py`), so a rewrite in place misses even when
it keeps the size and mtime, and a touch or a copy of the same bytes still hits. A value built from many
files (a Scheduler, the fast-load tables) cannot be read from one descriptor, so its builder takes a
`guard` of the files' full stats and symlinks before and after the build and keeps the value only when the
two agree. The guard is a stat rather than a digest because it compares two moments of one build, and a
digest would hash the bundle's 1.5 GB of floor files on every cold build.

**The augmented schema** (`sass-isa/tools/sass_assemble_reserved.py`). Its cache is keyed on the sha256 of
the schema's and the reserved-override sidecar's bytes and the interpreter's identity. The build runs in a
fresh `python -I -S` that loads only `sass_assemble_augment` and what it imports, and that child's code map
is recorded. An entry is served only while `identity.would_load` says a fresh build now would load the
same bytes, so a fix to the transform misses on an in-place checkout and a byte-identical checkout
elsewhere hits.

**The viewer's raw corpus digests** (`sass-isa/tools/rowcache_io.py:_raw_sha_memo`). A caller that may
trust a file's hash only while it is at most a day old cannot use the digest memo, which keeps no time. It
keeps a `Store(code=False)` entry of the sha256 and the time its hash began instead, keyed by the file's
path and full stat with an empty read set, and hashes the file in full again once the entry is too old.

**The verifier identity** (`studio/kerneltools/python/kerneltools/sassedit/identity.py`) names the
verifier that a `nvidia_mimicry` verified record is bound to, and the workflow pool keys its warm workers
on the same trees (`_workflow_pool_identity.py`). It covers by content every file of the verifier's trees
(`sass-isa/tools`, the stall tree, `sass-isa/timing`, `sass-isa/schemas`, `core/rsi_core`, the `kerneltools`
package and the measured smmodel data) and every directory symlink by its target. The scheduler bundle,
the binaries and the native libraries the scheduler loads, the interpreter, the installed packages and the
environment knobs the deciding code reads enter beside the trees. Any part that fails gives no identity.
The walk skips docs (`*.md`), tests, bytecode and caches, the knob registry `core/rsi_core/env.tsv`, and
editors' swap, backup and temporary files (`walk_skip_file` and `walk_skip_dir` in `identity.py`, which
serve the walk, the file watch and the pool alike). Any other edit in the trees moves the identity,
whether the verifier reads that file or not. The walk (`walk_tree`) and the hashing (`stat_digests`) run in
the native library libidwalk (`core/native/idwalk`, built by `make idwalk-native`). A missing or stale
library raises `rsi_core.idwalk.Unusable` naming that command, and a verdict lookup then reports a record
it cannot confirm rather than reading it as unverified. `RSI_IDWALK_NATIVE=0` selects the legacy Python
walk, and `shadow-strict` compares the two and raises `ShadowMismatch` on any difference.

## 6. Known limits

- **Shared writable mappings.** A write through a shared memory mapping can leave all five stat fields
  unchanged, because Linux moves the mtime only on the first write fault to a clean page. Every
  stat-keyed check misses such a write. Editors and build tools write through `write(2)`, so this is an
  accepted limit. Hashing on every hit would close it at a measurable cost.
- **Directory renames above a search place.** A directory renamed during a compile above a search place
  (a project's parent) is not detected. Every directory from a search place down to what the scan looked
  for is. `Reads.of` and `Reading` also do not see a plain directory renamed into a file's path between the
  read and the capture, because a directory's ctime moves whenever an entry in it changes, and checking
  it would refuse every computation that writes beside what it read. Symlinks on the way are checked, and
  the NVRTC scan checks its directories itself.
- **The pre-step's nvcc search path.** A pre-step build runs nvcc, which also searches the system include
  directories and the directories in `CPATH`, `C_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH` and
  `NVCC_APPEND_FLAGS`. The scan does not model those, so a header found only there is not in the set.
- **Front-end macros in computed names.** A computed header name that spells a macro the compiler's front
  end defines, outside the `__X__` form that makes the reads unknown (for example
  `__CUDA_ARCH_FEAT_SM90_ALL`), is followed only through a file's definition of it, not the front end's
  value.
- **Bytecode the watch passes unread.** Bytecode written after its source's ctime is not compared, so two
  kinds of stale bytecode are not seen: an edit that keeps the size and the mtime second and lands while
  the import compiles the source, and stale bytecode whose mtime was moved past the edit by hand.
  Comparing all recent bytecode would close the first, but it costs a compile per module in every process
  that keeps nothing. A module loaded by a loader the watch does not see counts by its source's ctime only.
  An open-code hook (`PyFile_SetOpenCodeHook`) whose stream gives other bytes than the file holds is not
  seen either, because the record names the file.
- **A window before the watch starts.** Another process rewriting or removing a stale bytecode file
  between a module's import and the watch's start is not seen. The packages `kernelbox`, `kerneltools`,
  `lineinfo_split` and `numscope` import `rsi_core` first to keep that set small. The window is mostly the
  interpreter's own start-up, about 30 to 300 ms depending on the entry point.
- **Installed files edited and restored.** An installed module counts by its RECORD while its file holds
  the RECORD's bytes, and the bytes it ran are taken to be those. So an edit by hand that is put back with
  the RECORD's bytes and the old mtime is not seen when bytecode compiled from the edit is older than a
  second before the watch began, or when the process loaded the edit and the RECORD's bytes came back
  before `code()` first looked. A change to a distribution's metadata alone (entry points, version) does
  not move the identity, and neither does a change to an editable install's finder.
- **Reinstalls under a running process.** After `uv cache clean` each installed file has one link and a
  ctime after a running process's start, so that process's installed modules first judged after the clean
  are unknown until it restarts. Installing an editable package again (`uv sync`, `pip install -e`) does
  the same, because it rewrites its RECORD.
- **Entries shared between trees.** Two worktrees or venvs share an entry only while the reader has loaded
  every module the entry's map names from an editable install or a site directory. A module the reader has
  not loaded is checked at the file the writer recorded, which is in the writer's tree, so an import in the
  reader finds its own file instead and the map misses even when the bytes are the same.
- **A cold site memo.** The first process with an empty site memo parses every RECORD of its site
  directories, about 200 ms of cold `code()`, and a process that keeps nothing never fills that memo.
- **Modules loaded by path.** A module that no import finds counts by the file the map recorded and the
  places the map's other modules give it. So a module that can no longer be imported at all still holds,
  and a place with no file is let pass, since most places are where a module that is not the loader would
  put the file. A loader that catches a failed load there and carries on (as `contract_guard` and
  `hardware_timing` do when a timing file is missing) then runs without a file the entry was made with
  while the map holds. A loader outside the map, or one that takes the place from somewhere other than its
  own file, is not followed.
- **Network file systems.** The race window assumes a local file system. A server clock that lags by more
  than 100 ms can stamp a write made during a compile as older than the compile.

## 7. Rules for a new cache

- Key a cache on what the caller sent, and hold it to what the computation read, through
  `rsi_core.identity`. Do not write a list of files, modules or tools by hand.
- Put a tool in the key with `identity.tool()`, and record Python code with `code()` (through a
  `Store`, a `CodeMaps` root, or `code_identity` in KernelScope) unless the value is a pure function of a
  tool's output.
- A computation that cannot say what it read stores nothing, and a failure is never stored.
- Write nothing for a request that keeps nothing (`serve_mode.keep_nothing`); a `Store` does this itself.
- Bound every persisted cache. A `Store` sweeps itself, and a cache with its own files marks each hit with
  `mark_used` and calls `sweep` on its root.
- Do not add a hand-bumped version constant. A few remain from before this design (for example
  `kernelbox/harness_ext_cache.py:KEY_VERSION`), and each should move onto `rsi_core.identity` rather
  than gain company.
