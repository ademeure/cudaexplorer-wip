# Imported kernels: CUDA Explorer as a viewer for DSL binaries

Contract of record for importing a prebuilt cubin from a Python DSL (Triton,
CuTe DSL, cuTile, or any tool that emits a cubin) and showing it from the
Python line down to the SASS row. Read this before changing any part of it.

## 0. Scope

CUDA Explorer never edits or recompiles DSL source. The Python source and every
IR are read-only. It does show everything the DSL's debug info gives: Python
source, each IR stage, PTX and SASS, cross-highlighted, with per-line SASS
counts, the latency model, stalls and profile metrics. On the cubin it offers
what it offers on any cubin: the SASS view, SASS edits, SASS diffs between
versions, and, once a launch is captured, run, bench, profile and trace. When
the DSL rebuilds the kernel, the open view can follow the rebuild and say what
changed.

## 1. What each DSL gives (no GPU needed)

All three compile for sm_100a and sm_120a on a box with no driver. Each cubin
has a `.debug_line` that names the Python file by its absolute path, so
`nvdisasm -g` and `-gi` give a Python file and line for every SASS row. All
three embed their PTX in `.nv_debug_ptx_txt`.

| | Triton 3.7/3.8 | CuTe DSL 4.8 | cuTile 1.6 |
|---|---|---|---|
| line info | on by default (`TRITON_DISABLE_LINE_INFO=1` turns it off) | **off**: needs `CUTE_DSL_LINEINFO=1` or `--generate-line-info` | on, always |
| inlined-at chains | yes (`-gi`, PTX `inlined_at`) | no (helpers are traced flat) | yes |
| IR stages with `loc()` | `.source`, `.ttir`, `.ttgir` (MLIR loc + callsite + names); `.llir` (`!DILocation`) | `cute_dsl_<fn>.mlir` from `CUTE_DSL_KEEP=ir-debug` (the `_clean.mlir` locs are useless) | Tile IR text, embedded in the cubin (`.nv.tileir.debug_txt.*`); `.nv.tileir.debug_line` maps SASS → Tile IR lines |
| metadata | `<name>.json`: num_warps, num_ctas, shared, scratch sizes, target | from the host IR only (all smem is dynamic; cluster dims are not in the cubin) | cubin EIATTRs (`REQNTID`, `CTA_PER_CLUSTER`, static smem); mangled name decodes the signature |
| param ABI | flat pointers and scalars, **plus two hidden trailing pointers** (global and profile scratch); a host TensorDescriptor is a 128 B CUtensorMap + shapes + strides | one by-value struct per `cute.Tensor` (pointer, dynamic shapes, dynamic strides); a TMA atom is a 128 B CUtensorMap built by the host | flat pointer + shapes + strides per array; TMA maps built by the cubin's `.nv.host` code from those params at every launch (§8.1 F8) |
| push hook | public: `triton.knobs.compilation.listener` | none public: wrap `cute.compile`, or watch `CUTE_DSL_DUMP_DIR` | none public: wrap `cuda.tile._compile.compile_tile`, or watch `CUDA_TILE_TEMP_DIR` |

A Triton build without the JIT's specialisation (`tt.divisibility=16`) gives
different SASS. The capture client therefore captures what the JIT really
built. It never rebuilds.



## 2. The pieces

```
  user's Python (any machine)                      the serve
  ┌──────────────────────────────┐   HTTPS via   ┌─────────────────────────────┐
  │ DSL compile ──hook──▶ kscope_capture ──────────▶ POST /api/import_binary    │
  │   (Triton/CuTe/cuTile)  │  bundle@1  │ gateway │   ├ artifact@1 (origin import)
  │                         └─▶ dir sink ─┘ (8 MiB)│   ├ IR sidecars + loc index │
  └──────────────────────────────┘               │   └ version + "import" event │
                                                 │ UI: imported mode, IR ladder,│
                                                 │     follow rebuilds          │
                                                 └─────────────────────────────┘
```

1. **`kscope_capture`**: a small Python package the user installs where the
   DSL runs. It hooks the DSL, turns every fresh build into a **bundle**, and
   delivers it (§3, §4).
2. **`import_binary`**: the serve op. It builds an `artifact@1` from the
   bundle's cubin without compiling anything, stores the IR stages as
   sidecars, and records a version (§5, §6).
3. **The UI's imported mode**: read-only Python, the IR Ladder, the SASS view
   with SASS editing, per-line performance, and follow-rebuilds (§7).
4. **Phase 2, run**: `kscope_capture` records one real launch in the user's
   process: the kernel's parameter bytes and what each address in them points
   at. The generated plan replays those bytes with every address re-pointed at
   a plan buffer (`[param_bytes]`), so the imported cubin runs, benches,
   profiles and traces like any other (§8).
5. **Load the edit back**: the `load_export` op turns a verified SASS edit of
   an import into a `kscope-load@1` load entry, and `kscope_capture`'s loader
   loads it in the user's own program in place of the cubin the DSL built. It
   refuses a program whose kernel has changed since the import
   (`capture/README.md`, "Load an edited kernel back into your program").

## 3. The bundle (`lineinfo-split/import-bundle@1`)

A directory, or the same tree as a `.tar.gz`:

```
bundle.json            the manifest (below)
kernel.cubin           exactly the bytes the DSL launched
kernel.ptx             optional; else the serve extracts .nv_debug_ptx_txt
sources/<n>.py         each user Python file the line table names, as it was at build time
library/<n>.py         each DSL/package file the line table names (read-only library tabs)
ir/<n>.<stage>.<ext>   optional IR stages, in pipeline order
launch.json            optional (phase 2): one captured launch (`import-launch@1`, §8.3)
launch/<n>.bin         the pre-launch content of small integer buffers the launch reads (§8.2)
```

```json
{
  "schema": "lineinfo-split/import-bundle@1",
  "subject": "triton.matmul_kernel",
  "producer": {"dsl": "triton", "version": "3.7.1", "capture": "kscope_capture 0.1",
                "host": "gpubox", "captured_at": "2026-01-01T15:00:00Z",
                "options": {"num_warps": 4, "num_stages": 3}, "env": {"TRITON_…": "…"}},
  "arch": "sm_120a",
  "cubin": {"path": "kernel.cubin", "sha256": "…"},
  "ptx": {"path": "kernel.ptx", "sha256": "…"},
  "kernels": [{"symbol": "matmul_kernel", "name": "matmul_kernel",
               "block": [128, 1, 1], "smem_static": 0,
               "smem_dynamic": 65536, "cluster": null,
               "params": [ {"name": "a_ptr", "kind": "ptr", "elem": "f16"},
                           {"name": "M", "kind": "scalar", "elem": "i32"},
                           {"name": "global_scratch", "kind": "ptr", "hidden": true,
                            "offset": 48, "bytes": 8, "buffer_bytes": 0},
                           {"name": "a_desc", "kind": "tensormap"},
                           {"name": "a", "kind": "struct", "bytes": 24,
                            "fields": [{"offset": 0, "kind": "ptr"}, {"offset": 8, "kind": "i32"}]}]}],
  "sources": [{"path": "sources/0.py", "origin": "/work/proj/mm.py", "sha256": "…"}],
  "library": [{"path": "library/0.py", "display": "triton/language/standard.py",
               "origin": "/venv/lib/python3.12/site-packages/triton/language/standard.py",
               "sha256": "…"}],
  "ir": [{"stage": "ttir", "dialect": "mlir", "path": "ir/0.ttir.mlir", "sha256": "…"},
         {"stage": "ttgir", "dialect": "mlir", "path": "ir/1.ttgir.mlir", "sha256": "…"},
         {"stage": "llir", "dialect": "llvm", "path": "ir/2.llir.ll", "sha256": "…"}]
}
```

Rules:

* `subject` is stable across rebuilds of "the same kernel": `<dsl>.<kernel
  name>`, plus a user-chosen suffix if they ask for one. The same subject
  means a new **version** of one artifact, which gives history and a SASS diff
  per rebuild. A different subject means a new artifact.
* `sources[].origin` is the path exactly as the line table spells it. The
  serve maps every line-table path to its shipped copy by this string. It
  **never** reads the user's disk: the serve and the DSL are usually on
  different machines. A relative path (a build that keeps the paths it writes
  relative, so that its bytes do not depend on where it ran) does not say what
  it is relative to, so `push` reads it from the one `--src-root` folder that
  holds it. With no `--src-root`, with none that holds it, or with two that
  hold different files under it, the file ships as a placeholder that says
  which.
* The DSL's own library files that the line table names (`triton/language/…`,
  `cutlass/cute/…`) ship too, capped at 64 files and 4 MiB. They show as
  read-only library tabs.
* `params` is best effort and may be absent. Phase 1 does not need it.
  `kind` is one of `ptr`, `scalar`, `struct`, `tensormap`, `bytes`. `hidden`
  marks an ABI parameter the user never wrote.
* Unknown keys are refused by name, as every CUDA Explorer contract does.
* Every file reference carries its `sha256`, and the bundle holds no file
  that `bundle.json` does not name.
* `library[].display` is the display path (§6), set by the capture: the part
  of the origin after `site-packages/` or `dist-packages/`. The serve cannot
  work it out, since it never sees the user's disk.
* `producer.dsl` is one of `triton`, `cutedsl`, `cutile`, `other` (a
  hand-pushed cubin). `ir[].dialect` is one of `mlir`, `llvm`, `tileir`,
  `ptx`, `text`; stage names are `[a-z][a-z0-9_]*` and unique.
* A param's `offset` and `bytes` are its place and size in the parameter
  buffer, as the cubin's `KPARAM_INFO` gives them. `buffer_bytes` is the size
  of the buffer a hidden pointer needs (Triton's scratch; 0 means pass null).
  A `struct` may list `fields: [{offset, kind, name?, bytes?}]`.

**The validator** is `kscope_capture.bundle.validate_bundle(dir | .tar.gz
path | .tar.gz bytes | {path: bytes})`. The capture client and the serve use
the same code (stdlib only). It returns a `Bundle` (`manifest`, `files`,
`digest`) or raises `BundleError` with a stable `code`: `unknown_key`,
`missing_key`, `bad_type`, `bad_schema`, `bad_subject`, `bad_arch`,
`bad_dsl`, `bad_sha`, `bad_path`, `path_escape`, `symlink`, `bad_member`,
`bad_archive`, `duplicate_path`, `duplicate_origin`, `duplicate_display`,
`duplicate_stage`, `duplicate_kernel`, `bad_origin`, `bad_stage`,
`bad_dialect`, `bad_param`, `missing_manifest`, `bad_manifest`,
`missing_file`, `unlisted_file`, `sha_mismatch`, `too_big`,
`too_many_files`, `not_text`, `bad_launch`, `bad_cubin`, `arch_mismatch`
(the cubin's SM number is not the bundle's; the `a`/`f` suffix is left to the
serve's `cuobjdump` check), and `missing_source` (the cubin's `.debug_line`
selects a file the bundle does not ship). It reads `.debug_line` itself,
with no CUDA tools, so the capture client can use `line_table_files(cubin)`
on a Mac to know which files to ship. `unpack_bundle(src, dest)` validates
first and writes nothing on a refusal. Caps: the `MAX_*` constants in
`bundle.py` (256 user files of 2 MiB, 64 library files of 4 MiB in all,
16 IR stages of 16 MiB, 128 MiB unpacked). A CUDA project's line table names
many more files than a DSL kernel's: a SASS-composed megakernel names 150.

## 4. `kscope_capture`: getting the binary in

Package `studio/kernelscope/capture/` (import name `kscope_capture`). It is
pure Python, has no dependencies beyond the stdlib, and is installable on its
own:

```sh
python3 -m pip install ./studio/kernelscope/capture   # from a CUDA Explorer checkout
```

Ways to turn it on, most to least automatic:

```sh
# 1. no code change: run the script under the capture shim
KSCOPE_URL=https://host:port/prefix/lineinfo KSCOPE_AUTH=$HOME/.config/kernelscope/auth \
  python -m kscope_capture run my_script.py args…

# 2. one line in the script
import kscope_capture; kscope_capture.enable()      # reads KSCOPE_URL / KSCOPE_SINK

# 3. by hand, for any cubin
kscope-capture push kernel.cubin --source mm.py --subject mine.gemm [--ptx k.ptx] [--ir ttgir=k.ttgir]
```

* **Triton:** `triton.knobs.compilation.listener` (public). It sees every
  compile, JIT included, with `metadata_group` naming every cached file
  (`.source`, `.ttir`, `.ttgir`, `.llir`, `.ptx`, `.cubin`, `.json`). A
  listener set before ours still runs, first. Cache hits are captured too
  (the serve dedups by sha); a hit whose line table names a moved file ships
  that file as a placeholder (below).
* **CuTe DSL:** wrap `CompileCallable._compile`, which every form of
  `cute.compile` goes through and which never caches. For the length of one
  compile: line info on, `KeepPTX`/`KeepCUBIN` into a private temp dump
  directory (set right after `apply_envar_settings`, on the options in use),
  and the `ir-debug` MLIR. Every setting touched is restored, and the fields
  of the compiled object's `artifacts` that the capture added are reset, so
  the object is as it would be without the capture. A `KEEP` artifact the
  user asked for is left where they asked for it. With such a setting CuTe DSL
  dumps into the user's own folder, and the ir-debug MLIR the capture asked for
  stays there too, because another process may share that folder. CuTe DSL
  names that file `cute_dsl_<function>.mlir`, so when two programs compile
  the same function into one folder at once, either may read the other's. Launch metadata comes from
  the ir-debug MLIR: `cutlass_launch_facts` on `cuda.kernel` (block,
  cluster), and the `dynamicSmemBytes` of the `cuda.launch_cfg.create` that
  launches the kernel, when it resolves to a constant. Releases before 4.6
  (4.5.2 is what the GPU MODE harness pins) have no `cutlass_launch_facts`:
  the block is then the create's `blockDim` and the cluster the
  `cuda.launch_cfg.cluster_dim` op on the same config. They also have no
  `CompileOptions._set_artifact_dump_paths`, so the capture sets the two
  dump paths itself, before it switches `KeepPTX`/`KeepCUBIN` on. A `@cute.jit` function
  called directly (JIT, cached) is **not** captured: forcing its artifacts
  would switch its JIT cache off.
* **cuTile:** wrap `cuda.tile._compile.compile_tile`, installed when
  `cuda.tile` is imported (its `_compile` loads lazily, at the first compile,
  too late for phase 2 to wrap `cuda.tile.launch`) (the JIT and
  `export_kernel` both import it at call time). It is private: the wrapper
  passes every argument through and reads only the result's `cubin` and
  `kernel_signatures`. If it is missing, the capture says so once and polls
  `CUDA_TILE_TEMP_DIR` for new cubins; that fallback misses builds served
  from cuTile's disk cache. The Tile IR text comes out of the cubin's own
  section, so nothing extra has to be dumped.
* **Kernel facts** come from the cubin itself, read with the standard
  library (`kscope_capture/cubin.py`): `KPARAM_INFO` (v1 and v2), `REQNTID`,
  `CTA_PER_CLUSTER`, static smem, and the arch suffix from the `-arch` the
  compiler recorded (else the PTX `.target`). A DSL's param spec is laid
  over `KPARAM_INFO` only when count and sizes agree; otherwise the params
  are plain `bytes`.
* **Source files** the line table names are read at build time: the disk,
  then `linecache` (notebook cells). A file under `site-packages/` or
  `dist-packages/` ships as a library file. One that cannot be read, or that
  does not fit the caps, ships as a one-line **placeholder** saying why, and
  the capture warns once. The bundle still validates and the SASS still
  shows.
* **Subjects:** `triton.<kernel>`, `cutedsl.<@cute.kernel name>` (the host
  `@cute.jit` name when one compile has several kernels), `cutile.<function>`,
  plus `.<KSCOPE_SUBJECT_SUFFIX>` if set.
* **Sinks:**
  * `KSCOPE_URL`: HTTPS POST through the gateway, with Basic auth read from
    `KSCOPE_AUTH` (a `user:password` line or `GW_USER=`/`GW_PASS=` lines; the
    file must be chmod 600; read by path, never logged). Plain `http` only to
    loopback. The server is verified by the system CAs, by `KSCOPE_CA` (a
    certificate file), or by `KSCOPE_PIN` (the certificate's SHA-256,
    checked before a byte is sent). Messages name only `scheme://host:port`:
    the URL's path holds the gateway's secret prefix.
  * A bundle whose `.tar.gz` is at most 6,000,000 bytes
    (`bundle.INLINE_MAX_BYTES`, the one constant the client and the serve
    share) goes in one request; a bigger one goes in 4 MiB chunks (§5).
    Every request body stays under the gateway's 8 MiB cap.
  * `KSCOPE_SINK=<dir>`: bundles are written atomically (a temp dir whose
    name starts with `.`, then a rename) as `<dir>/<subject>.<cubin
    sha12>/`. The serve can watch that directory when it is on the same
    machine (the inbox, §5).
  * With no address and no directory set, `run` sends nothing and writes
    each kernel as one `<subject>.<cubin sha12>.tar.gz` into the folder it was
    started in (`sinks.TarSink`), for the page's Import cubin (section 7). The
    kernel's first launch goes into the same file, and each further one
    (`KSCOPE_LAUNCH=all`) into `<subject>.<cubin sha12>.<record id12>.tar.gz`,
    because a bundle holds one launch. The last lines name each file, what it
    holds, and the home folder whose paths are in it: a bundle keeps the exact
    bytes the DSL built, full paths included. These files leave out
    `producer.host`, `producer.env` and `captured.host`, because a person
    hands them on. Each run writes its files anew, so a file holds what the last
    run captured: a rerun with `KSCOPE_LAUNCH=off` leaves no launch in it. A file
    at a kernel's name that is not the tool's own (another program wrote it since
    the run started, or it holds no bundle of that kernel) is never overwritten:
    the bundle goes beside it as `<subject>.<cubin sha12>.2.tar.gz` (and on), and
    the last lines say so. A run with `KSCOPE_LAUNCH=off` never keeps a file
    another process wrote with a launch in it. With a load directory set
    (`KSCOPE_LOAD`), `run` loads the edits and writes nothing.
  * The page serves the package as one file, `webui/kscope_capture.pyz`, which
    a person downloads from `webui/dsl.html` and runs with their own Python.
    `capture/build_pyz.py` writes it and its SHA-256 on that page.
* **Rules:**
  * A capture never changes what the DSL builds. The one exception is CuTe
    DSL's line info. With nvidia-cutlass-dsl 4.8.0 on sm_100a
    (`cute_elementwise` and `cute_tma`), the kernels' `.text` bytes
    and `cuobjdump -sass` are identical with and without it. Line info adds
    `.debug_line`, `.nv_debug_line_sass`, `.nv_debug_ptx_txt` and their
    relocations; `.nv.info` differs only in symbol indices, which shift
    because the symbol table grew.
  * A failed push warns once per subject and never raises into the user's
    program. Delivery runs on a background thread; at exit it waits up to
    `KSCOPE_FLUSH_TIMEOUT` seconds (default 60).
  * It dedups by cubin sha within a process.

The package's own guide, with install steps and per-DSL notes, is
`capture/README.md`.

## 5. The serve op `import_binary`

`POST /api/import_binary` (`serve/import_ops.py`), exactly one form:

```
{ "bundle_b64": "<tar.gz>" }                   ≤ 6,000,000 bytes of tar.gz
{ "upload": "<id>", "seq": n, "data_b64": …, "last": bool }   chunks, then:
{ "upload": "<id>", "commit": true }
{ "path": "<bundle dir or .tar.gz under a read root>" }       local dir sink
```

* The inline cap is 6,000,000 bytes (`kscope_capture.bundle.INLINE_MAX_BYTES`,
  read by both the client and the serve), not 6 MiB: 6,000,000 bytes are
  8,000,000 base64 characters, which fit the serve's 8 MiB body cap
  (`validate._MAX_BODY`, the gateway's too) with room for the JSON around
  them. A bigger bundle goes in chunks.
* **Chunks:** `id` matches `[A-Za-z0-9_-]{8,64}`, `seq` is 0..63, each chunk
  is at most 6,000,000 bytes decoded, and the chunk with `last: true` fixes
  the count. They wait under `<workdir>/.import_uploads/<id>/`. A commit
  that finds a chunk missing names it (`upload_incomplete`, "lacks chunk
  seq=1"). A commit removes the chunks, and so does an hour of silence (any
  later chunk sweeps). This is a carve-out from the serve's "deletes
  nothing" rule, for the op's own staging files only.
* **Read roots:** a `path` must resolve (after symlinks) under
  `KSCOPE_IMPORT_ROOTS` (`os.pathsep` separated) or `KSCOPE_IMPORT_INBOX`.
  With neither set, `path` is refused (`no_read_root`). Nothing else on
  the serve's disk is readable through this op. The bundle is read by one
  descriptor walk from its read root, every component opened without
  following a link, so a directory swapped for a symlink after the check is
  refused too.
* **`subject`** (optional, any form) is the bundle's subject said up front.
  It must match the bundle (`subject_mismatch`), and it puts the op on the
  artifact's lane (`artifact:imp__<subject>`), so an import and a SASS edit
  of one kernel queue instead of racing. Without it the op runs on the
  `@misc` lane and shares the serve's read gate. Once the bundle names its kernel,
  its family hold excludes deletion and its build lock serializes makers before
  the import binds the kernel's incarnation.
* **What the client sends** (`kscope_capture/sinks.py`), a strict subset
  of the above: an upload `<id>` of 32 lowercase hex digits; `seq` from 0
  with no gaps; at most 4 MiB of raw tar.gz per chunk; `last: true` on the
  last chunk only; the commit after it, whose reply is the import reply
  below. A chunk's reply only needs `ok`.

It is non-hermetic: it is gated like `recompile` (`allow_run`; 403 with
`--no-allow-run`) and runs under `build_lock` for its artifact name.
Steps, all fail-closed with a refusal in words (`{ok:false, stage, code,
error}`):

1. Read and validate the bundle with `kscope_capture.bundle.validate_bundle`
   (§3), in memory; nothing is unpacked. A refusal answers `stage:
   "validate"` with the validator's own `code`.
2. The arch: the validator already matched the SM number to `e_flags`. The
   serve adds the `a` bit (`import_ops.compat_says_specific`): the
   `.nv.compat` accelerator attribute (format 2, attribute 0x09, which
   `cuobjdump -elf` prints as `EICOMPAT_ATTR_CUDA_ACCELERATOR_TARGET`). A
   bundle `sm_120` on an `sm_120a` cubin, or the reverse, is refused
   (`arch_mismatch`). Some ptxas releases write no such attribute (the one
   nvidia-cutlass-dsl 4.5.2 ships, for a real `-arch sm_100a` build); then
   the `-arch` the compiler recorded in the cubin decides, and with neither
   the bundle's word stands. Both cases add a note to the artifact. An `f`
   bundle arch is accepted on a plain cubin, since nothing in a cubin tells
   `f` apart.
   Every `kernels[].symbol` must be a function of the cubin
   (`unknown_kernel`). A cubin this serve's nvdisasm cannot read is
   `disasm_failed`, naming the arch.
3. Build the artifact from the cubin (`import_artifact.build`): the same
   disassembly passes phase A uses (`_disassemble_pair(c, c)`: `-gi -hex`,
   `-c -plr -lrm narrow`, `-g`), with every line-table path spelled as its
   display path (`nvtools.parse_disasm(file_key=…)`); then flow, latency
   and attribution; `nvdisasm -gp` for the SASS→PTX line of each row; the
   `loc()` resolver over each IR stage and the PTX; cuTile's
   `.nv.tileir.debug_line` for `row.ir`. No splitter, no verify, no
   compiler.
4. Persist, through the compile-generation transition a recompile uses
   (patch stack reset, cubin swap, artifact visible, in that order):
   * The cubin as the artifact's base cubin (`<workdir>/<name>/<name>.cubin`),
     so textedit, sass_diff and kbox_reschedule work unchanged. A SASS edit
     of an import re-reads its rows with the same display-path map and
     re-reads `row.ptx_line` / `row.ir` from the patched cubin
     (`serve/edit.py`, `import_artifact.restamp_rows`).
   * The IR stages as sidecars: `<workdir>/<name>/ir/<n>.<stage>` (the
     current import) and `ir/by-sha/<sha256>` (every import, so an older
     version's text stays readable). `GET /api/import_ir?name=&stage=
     [&version=]` answers `{ok, name, stage, dialect, lines, sha256, text}`
     and checks the text against the sha its artifact records
     (`sidecar_mismatch` otherwise).
   * The index row: `live: true`, `origin: "import"`, `dsl`, `subject`, and
     no `source` (so `_find_source` answers None).
   * A version snapshot (`lineage.kind: "import"`), the experiment-tree
     event (op `import_binary`, store kind `import`), the import record
     `<workdir>/<name>/import.json` with the ptxas check of §11, and one
     line in `<data>/import_events.jsonl`.
5. Reply: `{ok, stage: "done", name, artifact, subject, dsl, dsl_version,
   arch, verdict, version_id, previous_version_id, kernels, diff, cubin,
   cubin_sha256, ir_stages, patches_invalidated, event_seq, elapsed_ms,
   version_row, notes}`. `verdict` is the ptxas check (§11): `{state, why?,
   next?, ptxas: {cubin, server}}`. `diff` is null on a first import, else
   `{sass_rows_changed, rows_before, rows_after, added, removed, changed,
   renamed_only, encoding_only, identical, functions: {<sym>: {…,
   registers_before, registers_after}}}`: `/api/sass_diff`'s
   register-normalized diff over the two artifacts' rows and their
   instruction words, plus each kernel's `EIATTR_REGCOUNT`.

The artifact name is `imp__<subject>`, every character outside
`[A-Za-z0-9_-]` turned into `_`. The one exception is a starting kernel that a
DSL built (`demo_triton_dsl`): the starting install names it in process with a
keyword that no request carries (TUTORIAL_BUNDLES.md, "A starting kernel a DSL
built"), so its import record, launch and index row are an import's under that
name, and `import_launch` by subject never reaches it. An import never overwrites an artifact
that is not an import (`name_taken`), nor one that holds another subject
with the same name (`x.a` and `x_a`: `subject_collision`, even for the
same cubin). Re-importing the cubin the artifact
already holds (same sha256), once it passes the cubin checks of step 2,
writes nothing and answers the existing version with `unchanged: true`: no event, no experiment node, even when the
bundle's IR or `captured_at` changed. The one write it may make is the ptxas
check (§11) of an import that does not have one yet.

**Follow rebuilds** read `GET /api/import_events?since=&wait=[&name=]`
(HTTP thread, no op, no lane): `{ok, events: [{seq, kind: "import", t, at,
name, subject, dsl, arch, version_id, previous_version_id, cubin_sha256,
captured_at, host, form, diff}], seq}`, the events after `since`, held up
to `wait` seconds (at most 25) when there are none. `t` is the import time
in epoch seconds and `at` the same time in ISO 8601 (UTC). With no `since`
the reply is the cursor alone (`events: []`), at once: a follower's first
call. At most 16 polls wait at once; more
answer at once with `busy: true, retry_ms`. The log keeps the newest 1000.

**The inbox.** With `KSCOPE_IMPORT_INBOX=<dir>` (and `allow_run`), a serve
thread imports each bundle the capture's dir sink renames into that
directory (a directory with `bundle.json`, or a `.tar.gz`), through the
ordinary dispatch (actor `import-inbox`), oldest first, once a second.
Names starting with `.` are a sink's temp files and are skipped. A busy
(409) or failed (5xx) dispatch is retried on the next scans, up to five
tries; a refusal of the bundle itself (4xx) is final for that file until
it changes. An entry is known by a digest of the names, sizes, times and
inodes of its files, so a bundle corrected in place is imported again, and
an entry is forgotten only when it leaves the directory. On its
first start the inbox marks what is already there as seen; what it has
seen is kept in `<workdir>/.import_inbox.json`, so a restart imports
exactly what arrived while it was down. It never moves or deletes the
user's files. `GET /api/status` has an `imports` block: the read roots,
the inbox and its last result, and the caps.

**Where the validator comes from.** The serve imports
`kscope_capture.bundle` when it is installed, else the in-unit copy at
`studio/kernelscope/capture/` (`lineinfo_split/_capture.py`). The live
serve's venv has no install, so it uses the in-unit copy.

## 6. The imported artifact (additions to `artifact@1`)

```
origin:        "import"
kernel:        the subject ("triton.vadd_kernel")
import:        {subject, dsl, dsl_label, dsl_version, producer, captured_at,
                host, bundle_sha, cubin_sha256,
                source_paths:  {"<display path>": "<origin abs path>"},
                library_paths: {"<display path>": "<origin abs path>"},
                kernels: [{symbol, name?, block?, cluster?, smem_static?,
                           smem_dynamic?, params?, registers?}],
                registers: {<sym>: n}, ptx_from: "bundle" | "cubin",
                tileir_stage?}
files:         [{path: "<display path>", orig_source, read_only: true, lang: "python"}]
               (the file with the most SASS rows first)
orig_source:   files[0]'s text, for readers that show "the source"
library_files: [{path: "<display path>", source, insn_count, read_only, lang}]
               from the bundle's library files, never the serve's disk
ptx_source:    the bundle's PTX when its lines are the embedded copy's, else
               .nv_debug_ptx_txt (NUL-separated lines made newlines)
ptx_loc:       {line_src, chains, loc_index, loc_source, from}: the PTX's
               lines, the same shape as a stage's
ir_stages:     [{stage, dialect, lines, sidecar: "ir/<n>.<stage>", sha256,
                 loc_index: {"<file>:<line>": [ir lines]},
                 line_src: [[file, line, col] | null per IR line],
                 chains: {"<ir line>": [[file, line, col], …]},
                 loc_source: "ir" | "sass" | "none", from?: "cubin"}]
lineinfo_mode: "project-first"
functions.<sym>.flow / latency / attribution: unchanged (attribution
               compares whole display paths, not basenames)
row.file:      the DISPLAY PATH, not the basename (also in
               row.inline_frames and row.deep_file)
row.ptx_line:  from -gp: a line of ptx_source
row.ir:        {"<tileir stage>": n} where the DSL gives a direct table (cuTile)
```

* **Display paths:** each absolute origin relative to the longest common
  directory of the bundle's absolute user sources (one file: its basename), and
  each relative origin as it is spelled; a relative origin that an absolute one
  would also show as is refused (`display_collision`). A library
  file keeps the bundle's `display` (`triton/language/core.py`). They are
  unique by construction: basename joins are exactly what breaks on
  `core.py`. In the rare case a library display equals a user display, the
  library file becomes `site-packages/<display>` and a note says so. The UI
  joins imported rows by exact path.
* **Project-first:** a row that nvdisasm `-gi` places inside inlined library
  code (`tl.cdiv` in `triton/language/standard.py`) sits on the user line
  that called it; `deep_file`/`deep_line` keep the library frame, and the
  library file's `insn_count` counts those rows too.
* **The `loc()` resolver** is one module, `import_loc.py`:
  * MLIR text: `#locN = loc(...)` aliases, inline `loc(...)`, `callsite(a at
    b)`, `fused[...]` (and `fused<…>[...]`), named `"x"(...)`, ranges
    (`"f":1:2 to 3:4`) and `unknown`. The last `loc(` on a line is the op's;
    an alias-definition line is metadata and gets no `line_src`.
  * LLVM `!dbg` → `!DILocation` with `inlinedAt`; a define line's
    `!DISubprogram`; a scope's `!DIFile` (directory + filename).
  * PTX `.file` and `.loc` with `inlined_at`: a `.loc` places itself and the
    instructions after it, through nested inline-asm `{ }` scopes, until the
    next `.loc` or the function's own closing brace.
  * Each IR line gets its innermost user-file location plus the chain; every
    frame of the chain is indexed, so a click on a call site also finds the
    inlined IR. A frame in a file the bundle does not ship is dropped; an
    unreadable location is counted and noted, never guessed.
  * Tile IR text has no locations: its lines are placed through the SASS
    rows (`loc_source: "sass"`), from `.nv.tileir.debug_line` (a DWARF 2
    line program whose rows name the `.nv.tileir.debug_txt.<hash>` text;
    each sequence's function comes from its relocation, and a row covers
    every address up to the next row, so nearly every instruction is
    placed: 1327 of 1328 in `cutile_matmul`). A PTX with no
    `.loc` (the embedded copy) is placed the same way from `-gp`.
  * When the bundle has no Tile IR stage but the cubin carries one, the
    stage is added from the cubin (`from: "cubin"`).
* Fields that do not apply are **absent**, not empty or false: `split_source`,
  `parts`, `equivalence`, `nvcc_flags`, `ptxas_opt`, `verified`. Every reader
  of those must treat absent as "not a source build". That is the
  source-optional audit in §9.

## 7. The UI

`webui/importview.js` (`window.KImport`) owns the imported mode; app.js stays
the join hub.

* **Import cubin** (`webui/cubinimport.js`). The New kernel dialog's "Import cubin…"
  opens a dialog where a person picks or drops one `.cubin` with its PTX,
  source and IR files if they have them, the folder that holds them (at most
  200 files, read at every level), or one bundle (`.tar.gz`) that
  kscope_capture wrote, so no package needs installing. `webui/dsl.html` is
  the person's guide to those files for Triton and CuTe DSL, by hand and with
  an agent, and both dialogs link to it. For loose files the
  page reads the cubin's arch, entry kernels and line-table files the way
  `kscope_capture` does, matches each file to the one line table path that
  shares the most of its name and folders (`matchSources`: two that fit alike
  are never guessed, and a folder's own `core.py` never stands for a
  library's), leaves out what came with a folder and the line table does not
  name, and writes the bundle `make_bundle_files` would
  (`producer.dsl` as the person picks it, `version` "unknown"). Files picked
  from several folders add up, because a Triton cache keeps the cubin and IR
  apart from the source. A later file of a name already chosen takes its
  place, and a later cubin starts the choice again, so one build's source
  never goes with another build's cubin. The page says before it asks what
  is missing and what to do: no cubin, a cubin with no kernel, a file of the person's own that the line table
  names and nobody chose, files of one name that it cannot tell apart, a text
  over the serve's caps or not UTF-8 (`overCap`), and a subject over 123 characters
  (a kernel's name is `imp__` and the subject, at most 128). A library's own
  file (under `site-packages` or the toolkit's headers) never stops an
  import: the bundle holds a note in its place, as `kscope_capture`'s
  placeholder is, and the status line counts it. For the person's own files
  the button "Import without them" does the same. Triton's `.source` file is
  the first compiler stage, and its `.json` is left out. A cubin with no line
  information imports, and the status line says so. Then it posts
  one inline `import_binary {bundle_b64, subject}` of at most 6,000,000 bytes
  and opens the import, or loads it again when it is on screen. The page
  offers it where `/api/status` says `page_import`: every serve that is not
  public, and a person's own serve on a public install
  (`page_surface.page_imports`), where each import costs one build of the
  person's hour (`person_budget._COMPILES`) and a full workspace refuses it
  (`usage.grows`). A shared public serve and a visitor's preview offer none.
  `import_launch` stays closed on every public serve. There a request's
  bundle still has its `launch.json` checked, so a malformed one refuses the
  bundle, but a valid one is refused in the reply and never stored while the
  cubin imports (`import_launches._bundle_launch`), unless
  `KSCOPE_IMPORT_RUN` is on, when the launch moves to our own build of the
  import's PTX (§12). The starting kernels'
  install, which a public serve also runs, keeps the launches of the
  release's own bundles.
* **Hostile cubins:** what the import reads out of a cubin stays within a
  small multiple of its size, so a crafted cubin of a few megabytes cannot
  hold gigabytes or hours in the worker that checks it. Sections may share
  bytes, as `.nv.merc` copies do with the originals in sm_100 cubins.
  `kscope_capture` counts those bytes once per section and refuses with
  `bad_cubin` if the non-NOBITS section sizes add up to more than
  `MAX_SECTION_BYTES_SHARE` (4) times the file size or the section names
  total more than `MAX_SECTION_NAME_SHARE` (4) times the file size.
  It also refuses with `bad_cubin` a line program header that
  lists more than `MAX_LINE_TABLE_ENTRIES` (65,536) directories or files
  (the page reads the same cap), file tables that spell out more than
  `MAX_LINE_TABLE_PATH_BYTES` (16 MiB) of paths, a LEB128 number over
  `MAX_LEB128_BYTES` (16), a `DW_LNE_set_address` operand over 8 bytes, and
  a header whose tables run past where it says it ends (a DWARF 5 entry
  keeps only its path and directory). It refuses with `too_big` an embedded PTX over
  `MAX_PTX_BYTES` and an embedded Tile IR over `MAX_IR_BYTES`, the caps the
  bundle's own files meet. The serve reads symbol names up to 4 times their
  string table (`import_loc.SYMBOL_NAME_SHARE`; past it the import check
  reads unverified), at most `import_loc.MAX_TILEIR_ROWS` (1,048,576)
  Tile IR line rows, and the innermost `import_loc.MAX_CHAIN_FRAMES` (64)
  frames of an IR location chain; a location more than 64 references deep
  reads as unresolved, and the stage counts it. An MLIR or LLVM IR stage keeps
  at most one chain frame per character of text (`import_loc.CHARS_PER_FRAME`
  is 1), as PTX does. The other PTX functions the kernels list
  hold at most `import_artifact.COMPONENT_ROWS_SHARE` (4) times the PTX's rows;
  past either, a line keeps its own frame and a kernel its own PTX.
  During the import build, `RLIMIT_DATA` bounds the PTX parse and its rows by
  the person's memory cap, when set, less current cgroup usage and a 512 MiB
  reserve if the person has a cgroup. An upload that exceeds this allowance
  is refused with `import_memory_limit` and nothing is written.

* **Header:** the `#equiv` slot shows a badge such as `imported · Triton
  3.7.1 · sm_120a · 15:02:11 from gpubox` (the capture time in the viewer's
  clock). Its hover names the subject and bundle. A **follow** button sits
  next to it (below).
* **Source tabs:**
  * One tab per shipped file, keyed by display path: the user's files, then
    the library files as `lib` tabs. `deriveFiles` never invents a
    `<kernel>.cu`; a bundle with no source shows one empty tab named
    `(no source shipped)`.
  * Python, read-only, with Monaco's own python grammar (the one chunk
    `vendor/monaco/vs/python-Cr0UkIbn.js`, from the same Monaco 0.55 build).
    A hand-pushed cubin (`dsl: other`) names each file's language by its
    extension (`cuda`, `python` or `plaintext`), since its sources are often
    CUDA.
  * `LiveEdit.editable()` is false for an import, even on a serve that
    allows runs: no split view, no recompile, no dirty state, no fork to
    `_live`, no file watch. The source header says "imported — the Python is
    read-only here" (for `dsl: other`, "its sources are read-only here"); the
    artifact's first note and every import refusal say the same per DSL.
  * The launch pane hides its build verb, and every verb refuses in words
    ("needs a launch plan — imported DSL kernels run in phase 2"). The
    Re-import verb for a `path` bundle is not built yet.
* **File joins** go by the exact display path (app_traces.js `fileKeyOf`,
  srcstack.js and `provenance.py` rule 1). Three files named `core.py` are
  three files. Rows are project-first (§6): a row inlined from
  `ref/core.py` sits on the user's `core.py` line that called it, and its
  source stack's deepest frame opens `ref/core.py` itself.
* **The IR Ladder** (pane id `ir`, shown on the first import of a session):
  tabs in pipeline order, Python → each `ir_stages` entry in its own order →
  PTX → SASS. The SASS tab jumps to the SASS pane.
  * The pane registers with the first imported artifact, not at page load,
    so a session that only views CUDA kernels has no IR Ladder pill (a CUDA
    build has no stages between its source and its SASS; its PTX is the PTX
    pane). The header's subtitle names the stages (Python → IRs → PTX →
    SASS) and its title tip says what the pane is in one sentence; a CUDA
    kernel shown after an import gets the full description as the empty
    state.
  * Registering late must not lose the user's choice: a layout restore, an
    undo or close-all made before the import keeps the saved `ir` state
    (panes.js merges into the saved maps), a layout that predates the pane
    gives it its default (hidden), and a `#pane=ir` link waits for the
    registration (app_nav.js `revealPane`; the markup carries
    `data-lazy-pane="ir"`, and `Panes.registerPane` dispatches
    `kscope:pane-registered`). On a CUDA kernel the link warns as an
    unknown pane does.
  * Stage text loads on demand from `GET /api/import_ir?name=&stage=` (JSON
    `{ok, text}`, or the plain text). Its lines are counted as the serve
    counts them (a final newline ends the last line). The PTX rung reads
    `ptx_source` unless `ir_stages` carries a stage named `ptx` (or of
    dialect `ptx`).
  * Every ladder row carries the `data-lk` line key (`<display
    path>:<line>`) of its `line_src` entry, the same key SASS rows carry. So
    the page's one line-level hover and click-to-pin path (app_sass.js
    `applyLineHl`) joins it to the source and SASS panes. app.js calls
    `KImport.onLineKey(key, srcEl)`, and the ladder marks its own rows from
    `loc_index` and puts a count on every other rung's tab.
  * Exact joins: SASS → PTX by `row.ptx_line`, PTX → SASS back the same way,
    SASS → Tile IR by `row.ir[import.tileir_stage]` (`tileir` when the
    artifact does not name the stage). When a stage's `line_src` is all
    null, its lines reach Python through those SASS rows instead (the serve
    already does this for cuTile, `loc_source: "sass"`).
  * PTX `line_src`: the serve's `ptx_loc` (its `.loc`/`inlined_at` join, or
    `-gp` through the SASS rows for a `.loc`-less PTX). Without it, parsed
    in the browser from `.file` and `.loc`, mapped to display paths through
    `import.source_paths` and `import.library_paths`. An unknown file stays
    unjoined.
  * Keyboard: with the ladder focused, ↑/↓ move a pinned selection through
    the joined rows; Escape releases it, as everywhere.
* **Per-line performance:** the Python rung is a table, one row per Python
  line that owns SASS rows: rows, runs (separate stretches of the listing),
  cycles (per row, `stall + wait_cycles` from the latency model), share of
  the modelled cycles, and a strip of where the rows sit. A line whose
  rows are spread is marked, and its tooltip gives the spread. It counts the
  rows the SASS pane lists (the dead NOP tail cut). The Source pane's heat
  lane counts the same rows per line, joined by display path.
* **Follow rebuilds** (setting `import.follow`, default on; the badge's
  follow button is the same setting):
  * The UI long-polls `GET /api/import_events`: first with no `since`,
    which returns the cursor at once, then `?since=<seq>&wait=25`. A 404
    turns the button grey ("this page has no import events"). Errors back
    off to 30 s. Each poll carries `X-KScope-Poll: 1`, so a people front
    takes it for the page's own poll, not its person's action, and answers
    it itself while their serve is stopped (`events: []`, `resting`, and a
    `retry_ms` the page waits). A hidden tab sends none, and catches up from
    its cursor once shown.
  * Every import event refreshes the picker. An event for the subject on
    screen reloads it in place (`AppLive.reloadKernel`). The ladder tab, the
    SASS, ladder and source scroll, and the pinned Python line
    (`AppLive.selectLineKey`) are put back. A live artifact's load also
    re-reads its patch stack and re-renders the SASS pane when that lands,
    which releases a pin; the line is put back once more on that
    `kernelscope:active-sass` event.
  * A banner shows `rebuilt <time> from <host> · +a / −r SASS rows · n → m
    rows · registers x → y`. Rows are counted on the rows the SASS pane
    lists (so the banner agrees with the diff view); registers are
    `import.registers` (the cubins' `EIATTR_REGCOUNT`) when both builds
    carry them. The event's own `diff` (the serve's register-normalized
    one) is not what the banner shows. **SASS diff vs previous** turns on the
    SASS pane's diff mode against the artifact the reload replaced, which
    the page still holds (`SassDiff.useReference`, a transient reference:
    nothing is pinned on the serve).
  * Turning follow off stops the poll. Turning it back on keeps the cursor,
    so a build that arrived meanwhile lands then. Leaving the imported mode
    drops the cursor. A replayed event whose build has the same
    `bundle_sha` reloads without a banner.
* **SASS edit:** the whole-function SASS editor works as it does today (the
  index row is `live: true`). Applying an edit makes a patch on the imported
  base cubin. The editor's after-apply verb is forced off and disabled for
  an import until the kernel has a plan.

### What the UI reads

These are the names the UI relies on. The UI's fixture artifacts are made by
the serve's own importer, so a rename on either side must change both.

| Where | What |
|---|---|
| artifact | `origin: "import"`; `import.{dsl, dsl_version, captured_at, host, subject, bundle_sha, source_paths, library_paths, registers, tileir_stage}`; `files[].{path, orig_source, lang: "python"}`; `library_files[].{path, source, insn_count, lang}`; `ptx_source`; `ptx_loc.{line_src, loc_index}`; `ir_stages[].{stage, dialect, lines, loc_index, line_src}`; `functions.<fn>.{split_insns, latency, flow}` |
| row | `file` (display path), `line`, `deep_file`/`deep_line`, `inline_frames` (display paths; an older artifact also has the `inline` pairs), `ptx_line`, `ir[<tileir stage>]`; `part` absent or null |
| absent fields | `parts` (read as `[]`), `split_source`, `equivalence`, `verified`, `nvcc_flags`, `ptxas_opt` |
| index row | `live: true`, `origin: "import"`; the file is `imp__<subject>.json` |
| `GET /api/import_ir?name=&stage=` | `{ok: true, text}` (or `text/plain`); a refusal `{ok: false, code, error}` shows in the ladder |
| `GET /api/import_events[?since=&wait=]` | `{ok, seq, events: [{seq, kind: "import", name, subject, version_id, previous_version_id, at, host, ...}]}` (§5); an event with no `kind` is taken as an import. Phase 2 adds `{kind: "launch", name, launch_id, symbol, cubin_sha256, current, gpu, sm, at}` (§8.4) |
| artifact, phase 2 | `import.cubin_sha256` (the current build), `import.launches[].{id, symbol, cubin_sha256, grid, block, smem_dynamic, cluster, gpu, sm, captured_at, host}` (§8.4, overlaid by the serve), `import.kernels[].params[].{name, offset, bytes}` (the site names) |
| `POST /api/plan` (read), phase 2 | the `import` block of §8.8 "The Plan tab's replay view" |
| `GET /api/status` | `ui.import_verbs` (§8.8); `uicaps.js` holds the same list as its fallback |
| page seams | `KImport.onLineKey`, `KImport.active`, `AppLive.sassRow(s)`, `AppLive.selectLineKey`, `SassDiff.useReference`, `SrcView.open(..., {language})`; phase 2: `KImport.canRun(fn)`, `KImport.need(fn)`, `KImport.verbs()`, `KImport.planPanelHtml`, the window event `kscope:import-changed` |

## 8. Phase 2: running an imported kernel

Every fact this part rests on was measured on real GPUs, an RTX PRO 6000
(sm_120a) and a B200 (sm_100a).

### 8.1 The replay primitive

A replay launches the imported cubin with the kernel's **captured parameter
buffer, byte for byte**. Only the 8-byte fields that held a device address
change: each is rewritten to `plan buffer base + the captured offset into its
allocation`. A plain pointer and a CUtensorMap's global-address field
(bytes 0..7 of the map) are the same operation. Grid, block, dynamic shared
memory and cluster dims are the captured ones. Nothing is re-encoded, and
nothing is re-derived from the DSL.

The reference is the kernel itself. The imported cubin, run on the plan's
inputs, is side 0 of every compare. A SASS-edited cubin is side 1. The DSL's
numerics are never recomputed.

Why this is exact:

| # | Fact |
|---|---|
| F1 | A CUtensorMap stores the global address raw in bytes 0..7. Bytes 8..127 do not depend on the address. `cuTensorMapReplaceAddress` writes exactly those 8 bytes. |
| F2 | The encoder needs a 16-byte aligned address, and 32 bytes for some geometries (interleave 32B; `16U4_ALIGN16B` with a `128B_ATOM_64B` swizzle). `cuTensorMapReplaceAddress` does **not** check that. Keeping the captured alignment is therefore the replay's job. |
| F3 | The map bytes do not depend on the device or the driver. A fixed set of maps hashes the same on an sm_120 board as on a B200 with another driver. |
| F4 | `cuTensorMapEncodeTiled` needs `cuInit` and a current context (`CUDA_ERROR_NOT_INITIALIZED`, then `CUDA_ERROR_INVALID_CONTEXT`). A GPU-less box cannot build a map. |
| F5 | The param-buffer ABI (`CU_LAUNCH_PARAM_BUFFER_POINTER`) carries CUtensorMap parameters correctly. This covers host buffer alignment 8, 16 or 64, an 85-parameter 5,320-byte buffer holding 40 maps, and launches with a cluster attribute. The comment in KernelBox's `param_packing` that says otherwise is wrong. |
| F6 | An sm_100a cubin's launch cannot be recorded on sm_120, even under stream capture: `cudaErrorNoKernelImageForDevice` (209). |
| F7 | A CuTe DSL cluster is a runtime launch attribute; the cubin carries no cluster. The KernelBox worker clusters only from `REQUIRED_CLUSTER_*`. Appending `EIATTR_EXPLICIT_CLUSTER` and `EIATTR_CTA_PER_CLUSTER` to the kernel's `.nv.info` makes the unchanged worker launch that cluster. |
| F8 | cuTile passes flat parameters: pointers, shapes and strides. Its TMA maps are built from them at every launch by the cubin's `.nv.host` code, so patching the pointers is enough. Its launch block is `(1,1,1)` with 0 dynamic shared memory. |
| F9 | Triton 3.7.1's `knobs.runtime.launch_enter_hook` sees only `name`, `function` and `stream`, not the arguments or the grid. |
| F10 | CuTe DSL host code calls `_cudaLaunchKernelEx` in `libcute_dsl_runtime.so`. That library exports `_cudaLaunchKernelEx` and `_cuTensorMapEncodeTiled`, links no libcuda, and imports only `dlopen`/`dlsym`. The GPU MODE submissions pass no stream (`compiled_func(a_ptr, …, l)`), so they launch on the legacy stream. |

### 8.2 Capturing a launch (`kscope_capture`, in the user's process)

**Mechanism: a CUPTI driver-API callback, through `ctypes`.** The capture
stays stdlib-only, as in phase 1.

* **Subscribe:** `cuptiSubscribe`, then `cuptiEnableCallback(domain=DRIVER_API)`
  for callback IDs 307 `cuLaunchKernel`, 442 `cuLaunchKernel_ptsz`, 652
  `cuLaunchKernelEx`, 653 `cuLaunchKernelEx_ptsz`, 477/478
  `cuLaunchCooperativeKernel(_ptsz)`. Only when the CUDA driver library
  loads in the process (`launch.cuda_driver_present`, a dlopen): on a
  GPU-less Linux box that has torch's CUDA wheels (libcupti, no libcuda),
  `cuptiSubscribe` kills the process with SIGSEGV, and a build-only capture
  is exactly that; without a driver the capture never touches CUPTI.
* **What the callback copies at `API_ENTER`**, reading host memory only:
  * the kernel's name from CUPTI's own `CUpti_CallbackData.symbolName`, which
    CUPTI fills for launch callbacks;
  * grid, block, dynamic smem and stream from the parameter struct;
  * the `CUlaunchConfig` attributes;
  * the parameter bytes: each `kernelParams[i]`, at the offset and size that
    the capture's own table gives. That table is the `KPARAM_INFO` of every
    cubin the phase-1 hooks captured, keyed by symbol. When the launcher used
    `extra`, the buffer is copied at the size `extra` states.

  A symbol missing from that table is skipped, which is also the filter:
  torch's own kernels are never recorded. When two captured cubins define
  the symbol with different layouts, the callback copies only a handle whose
  layout it learned outside the callback, and records the next launch. After
  the call, outside the callback, the driver's layout of the launched handle
  (`cu*GetParamInfo`) must equal the cubin's; a different one is another
  module's kernel of the same name: its record is refused and the handle is
  never copied again. The residual risk is the first launch of such a
  foreign kernel with fewer parameters than ours, which the callback would
  read past; kernel symbols of the three DSLs make that collision unlikely.
* **What it never does: call CUDA.** CUPTI documents driver and runtime calls
  from a callback as unsupported (they may deadlock). Such calls
  (`cuFuncGetName`, `cuKernelGetName`, `cu*GetParamInfo`) were seen to work
  inside the callback, but the product must not rely on that. Everything that needs the driver or torch runs
  outside the callback: sizing pointers (below), digests, content. It runs in
  the DSL wrapper once the call returns, or on the capture's delivery thread
  in generic mode. The user's launch proceeds untouched, on whatever stream
  the DSL chose, the legacy stream included, and the first (compiling) call
  included.
* **Finding `libcupti`:** torch's wheels (`nvidia/cu13/lib/libcupti.so.13`,
  `nvidia/cuda_cupti/lib`), then `$CUDA_HOME/extras/CUPTI/lib64`.
* **When CUPTI is unavailable:** CUPTI allows one subscriber, so nsys, ncu or
  torch.profiler may hold it. The capture then falls back to **stream
  capture**: `cuStreamBeginCapture(RELAXED)` on a private non-blocking stream,
  the DSL call, then `cuGraphKernelNodeGetParams` on each kernel node. The
  kernel does not run under capture, so the wrapper calls the DSL a second
  time normally. This works only when the capture can choose the stream:
  * Triton: torch's current stream;
  * CuTe DSL: a `CUstream` argument;
  * cuTile: `ct.launch(stream, …)`.

  Otherwise the capture says so once and the bundle ships without a launch.
  An exception from the captured pass is warned about, never raised: the
  real call runs next and its result or exception is the user's (capture
  can fail where the real call would not).
  The mode is decided when a recorded call opens, before it runs (a Triton
  or cuTile compile inside the call would otherwise find CUPTI taken only
  after the point where stream capture could start). A kernel node reports
  some attributes the launch never set (cluster (1,1,1), scheduling policy
  1, the sync-domain map {0, 1}, and the cubin's own required cluster); the
  capture reads those as not set.
* **Evidence:** proven on Triton 3.7.1, CuTe DSL 4.7.1 and 4.5.2, and
  cuTile 1.6.0 (B1–B3, E). Rejected alternatives, with reasons:
  * Triton's `launch_enter_hook`, because of F9;
  * rebuilding the bytes from DSL arguments, because CuTe builds its maps
    inside host code;
  * an `LD_PRELOAD` shim, `CUDA_INJECTION64_PATH` or GOT patching, because
    each needs native code (F10).

**Per-DSL hooks choose which call to record and name its buffers.** Recording
is driven by CUPTI; a hook only opens a window:

| DSL | Wrap | Names and geometry from |
|---|---|---|
| Triton | `triton.runtime.jit.JITFunction.run` (the `kernel[grid](…)` entry), passing everything through | the bound signature; torch tensors and `TensorDescriptor.base` |
| CuTe DSL | the compiled object's `__call__`, at class level | the `@cute.jit` signature; `from_dlpack` tensors, and `make_ptr` pointers (address only) |
| cuTile | `cuda.tile.launch` | the `args` tuple |
| other | `KSCOPE_LAUNCH_SYMBOL=<regex>` | none: buffers are named `alloc_<n>` |

* **Policy:** `KSCOPE_LAUNCH=first` (the default when capture is on) records
  the first launch of each (subject, cubin sha256). `all` records every
  distinct launch configuration, at most 16 per subject. `off` records none.
  The capture unsubscribes when nothing is pending. A launch is kept only if
  its symbol is a function of a cubin this process captured.

**The pointer map.** For every 8-aligned word of the parameter buffer whose
value lies inside a known allocation, the capture records a **patch**
`{at, buffer, offset}`. `offset` is the word's distance from the allocation's
base, so a pointer into the middle of an allocation replays into the middle
of its plan buffer.

A buffer is an **allocation**, not a tensor. Two views of one storage share
one buffer, each patch with its own offset, so aliasing survives the replay.
Allocations never overlap. Known allocations are, in this order:

1. the storage of the call's tensors (base and `nbytes`);
2. the torch caching allocator's `active_allocated` block holding the address
   (`torch.cuda.memory._snapshot()`);
3. the driver's allocation (`cuMemGetAddressRange`).

Also:

* **Tensor maps:** a patch on the first word of a 128-byte parameter at a
  64-aligned offset has `kind: "tensor_map"`, otherwise `"ptr"`. The kind
  drives validation and display only; the patch itself is the same.
  When such a parameter's first word is a device address and its other
  words below byte 64 are not, it is an encoded map, and its bytes 64..127
  are not scanned. CuTe DSL 4.5.2 leaves them as host stack contents (the
  B200 gpumode group GEMM: stale device pointers, stack addresses, a
  canary), which differ at every call without changing the output. Scanned,
  they became `ptr` patches to whatever live block a stale pointer hit, or,
  into freed memory, `unresolved` words that would block the plan. A
  128-byte struct with a second address below byte 64 is scanned whole.
  The residual risk is a map-shaped struct (an address at byte 0, none at
  8..63) with a real pointer in its upper half: that pointer is not
  patched. The DSLs flatten their structs (every 128-byte parameter of the
  captured fixtures is a map), and the capture warns (`map_upper_half`)
  whenever a skipped word is an address CUDA knows.
* **Alignment:** each patch keeps `align`, the largest power of two, at most
  256, that divides the captured address (F2).
* **Unresolved words:** a word that is a device address but cannot be sized
  (managed memory, host-mapped memory, a foreign pool) goes to `unresolved`.
* **Pointer tables:** a device array of pointers (a grouped GEMM's
  `ptr_A[]`, a MoE table) would replay stale addresses, because its entries
  live in device memory, not in the parameters. So after the call, every
  buffer a patch points into is scanned on the GPU (its pre-call copy when
  the wrapper took one, which is what the kernel could read; else its bytes
  after the call):
  * its 8-aligned words are read as u64, whatever its dtype;
  * any value inside a known live allocation is a hit;
  * a buffer with hits goes into `pointer_tables: [{buffer, hits, first:
    [offsets]}]`.

  This is one reduction per buffer, once per capture. v1 refuses a plan while
  a buffer is listed. After checking, a user may acknowledge a coincidental
  hit in random data (a u64 landing in a live VA range) with `[param_bytes]
  not_pointer_tables = ["b"]`. Still invisible: a pointer stored at a non-8
  offset, and a pointer into memory outside every known allocation.
* **No silent heuristic** (CUDA Explorer invariant 3, [AGENT_REFERENCE.md](AGENT_REFERENCE.md)
  "Invariants"): the launch record states what each patch rests on, and the
  plan refuses anything unresolved.

**Roles and content.**

* **Roles:** the wrapper digests each named buffer before and after the
  recorded call (torch reductions on the launch's stream, then one sync, once
  per capture). A buffer that changed is `written`, one that did not is
  `read`, and one the wrapper did not see before the call is `unknown`.
  `written` cannot tell write-only from read-modify-write (`C += A @ B`, an
  in-place update). That is why generated plans fill written buffers with a
  random recipe, not zeros (§8.5).
* **Content:** integer and bool buffers of at most 256 KiB each, 1 MiB in
  all, ship their pre-call bytes (index, offset and count arrays) when the
  argument itself gives their extent, as a torch tensor's storage does. Byte
  buffers (int8, uint8) never ship, nor a buffer whose allocation overlaps the
  memory of an argument passed as floating-point, bytes, an unknown type or a
  view of another type, nor one known only by the allocator block or driver
  allocation around it (a CuTe DSL tensor), which is rounded up and can hold
  other data past its end; the capture says why. Every other buffer ships only
  its geometry.

### 8.3 The launch record: `lineinfo-split/import-launch@1`

`launch.json` in a bundle (§3), or the body of `import_launch` (§8.4):

```json
{
  "schema": "lineinfo-split/import-launch@1",
  "subject": "gpumode.gemm_top2_sam.mnkl_dynamic",
  "cubin_sha256": "5a5f2b21…",
  "symbol": "kernel_cutlass_kernel_…",
  "captured": {"at": "2026-01-01T19:28:00Z", "host": "modal", "gpu": "NVIDIA B200",
               "sm": "sm_100a", "driver": 13000, "via": "cupti",
               "api": "cuLaunchKernelEx", "call": "JitCompiledFunction.__call__"},
  "grid": [1, 112, 1], "block": [192, 1, 1], "smem_dynamic": 226304,
  "attrs": {"cluster_dim": [1, 4, 1]},
  "params": [{"offset": 0, "bytes": 12}, {"offset": 12, "bytes": 12},
             {"offset": 64, "bytes": 128}, {"offset": 192, "bytes": 12}],
  "param_bytes": "<base64 of the whole parameter buffer>",
  "buffers": [{"name": "a", "bytes": 131072, "align": 256, "source": "arg",
               "arg": "data[0]", "dtype": "float4_e2m1fn_x2", "shape": [128, 1024, 1],
               "role": "read"},
              {"name": "c", "bytes": 1835008, "align": 256, "source": "arg",
               "arg": "data[6]", "dtype": "float16", "role": "written"}],
  "patches": [{"at": 64, "buffer": "a", "offset": 0, "kind": "tensor_map", "align": 256}],
  "unresolved": [],
  "pointer_tables": [],
  "scalars": [{"at": 192, "bytes": 12, "type": "i32x3", "value": [128, 2048, 1]}]
}
```

Rules. The validator is `kscope_capture.launch_schema.validate_launch(obj,
files, *, cubin=None, cubin_sha256=None)` (re-exported as
`kscope_capture.launch.validate_launch`; the serve reaches it through
`lineinfo_split._capture.launch_schema_module()`): stdlib only, shared by the
capture and the serve, with the refusal codes in brackets. It raises
`LaunchError`, a `BundleError`, so a bundle's `launch.json` refuses the bundle
with the launch's own code.

* **Closed keys:** unknown keys are refused by name (`unknown_key`,
  `missing_key`, `bad_type`). Required: `schema`, `subject`, `cubin_sha256`,
  `symbol`, `captured`, `grid`, `block`, `smem_dynamic`, `params`,
  `param_bytes`, `buffers`, `patches`, `unresolved`, `pointer_tables`.
  Optional: `attrs` (default none) and `scalars` (display only).
* **`captured`:** `at` (UTC, `…Z`), `via` (`cupti` or `stream_capture`),
  `api` and `sm` are required; `host`, `gpu`, `driver` (int) and `call` are
  optional. `api` is the driver entry point CUPTI saw (`cuLaunchKernel`,
  `cuLaunchKernelEx`, their `_ptsz` twins, `cuLaunchCooperativeKernel(_ptsz)`),
  or `graph_kernel_node` exactly when `via` is `stream_capture`. `sm` is the
  GPU the launch ran on, with the `a` suffix from compute capability 9.0 up
  (`bad_captured`).
* **`params`:**
  * it is the kernel's `KPARAM_INFO`, which is also `cu*GetParamInfo`: sorted,
    non-overlapping, `[{offset, bytes}]`;
  * the last parameter ends at `len(param_bytes)`, which is canonical base64;
  * the total is at most 32,764 bytes (`bad_params`).
* **`patches`:**
  * `at` is a multiple of 8, and the 8 bytes lie inside one parameter;
  * patches are sorted by `at`, so they do not overlap;
  * `kind` is `ptr` or `tensor_map`; a `tensor_map` patch is the first word
    of a 128-byte parameter at a 64-aligned offset;
  * `buffer` names a `buffers[]` entry;
  * `0 <= offset < bytes` of that buffer;
  * `align` is the captured address's alignment: the largest power of two,
    at most 256, that divides it (so a null word is never a patch);
  * all patches into one buffer imply the same base (`address - offset`)
    (`bad_patch`).
* **`buffers[]`:** `{name, bytes, align, source, role}` plus the optional
  `arg`, `dtype`, `shape` and `content`. `name` matches
  `[A-Za-z_][A-Za-z0-9_]{0,63}` and is unique. `source` is `arg` (a storage
  the call named), `allocator` (a torch caching-allocator block) or `driver`
  (`cuMemGetAddressRange`). `role` is `read`, `written` or `unknown`. `align`
  is the captured base's alignment (capped at 256), and it must agree with
  the patches. Every buffer is the target of at least one patch, and the
  captured allocations do not overlap (`bad_buffer`, `bad_patch`).
  `content` is `{path: "launch/<n>.bin", sha256}`: only on an integer or bool
  `dtype`, exactly `bytes` long, and within the caps above (`bad_buffer`,
  `too_big`, `missing_file`, `unlisted_file`, `sha_mismatch`).
* **`attrs`:** a closed vocabulary (§8.7): `cooperative` and
  `programmatic_stream_serialization` are 0 or 1; `cluster_dim` and
  `preferred_cluster_dim` are `[x, y, z]` of at most 16 CTAs;
  `nvlink_util_centric_scheduling` is 0 or 1 and `portable_cluster_size_mode`
  0 to 2; `launch_completion_event`, `programmatic_event` and
  `device_updatable_kernel_node` are recorded as `1` (present), so the plan
  can refuse them in words; the timing hints carry their values. An unknown
  attribute is refused (`bad_attr`), and so are grid, block and smem outside
  CUDA's ranges, and a grid that is not a multiple of `cluster_dim`
  (`bad_launch`).
* **`cubin_sha256`:** in a bundle it must equal the bundle cubin's sha256
  (`launch_cubin_mismatch`). Given the cubin, the validator also checks that
  `symbol` is one of its kernels (`unknown_kernel`) and that `params` equals
  its `KPARAM_INFO` (`param_layout_mismatch`), the serve's checks of §8.4.
* **`unresolved`** is `[{at, value, why}]`, `value` being the word at `at` in
  lowercase `0x` hex, never a patch site (`bad_unresolved`).
  **`pointer_tables`** is `[{buffer, hits, first: [offsets]}]`, from the GPU
  scan of §8.2: `first` lists up to 16 sorted, 8-aligned offsets
  (`bad_pointer_table`). Both are empty in a launch the plan can use as it
  stands.
* **`scalars`** entries `{at, bytes, type, value}` lie inside one parameter
  and overlap no patch or unresolved site (`bad_scalar`).
* **The record's id** is the sha256 of its canonical JSON (sorted keys, no
  spaces): `launch_schema.record_id`. The directory sink names a launch
  `<subject>.<cubin sha12>.launch.<id12>/`, holding `launch.json` and its
  `launch/<n>.bin`; the serve's inbox tells it from a bundle by the
  `launch.json` it holds and the `bundle.json` it lacks.

### 8.4 The serve: `import_launch`

A launch usually happens after the build, so it has its own op:

```
POST /api/import_launch  {"subject": s, "launch": {…}, "files": {"launch/0.bin": "<b64>"}}
```

It is gated like `import_binary` (`allow_run`) and runs on the artifact's lane
(`artifact:imp__<subject>`). A bundle's `launch.json` goes through the same
code at import time.

* **Checks:**
  * `subject` is an import (`not_imported`);
  * `cubin_sha256` is the cubin of one of the artifact's versions
    (`unknown_cubin`). A launch for an older version is kept for history, but
    only a launch of the **current** base cubin can drive a plan (§8.5);
  * `symbol` is a function of that cubin (`unknown_kernel`);
  * `params` equals that function's `KPARAM_INFO` from the stored cubin
    (`param_layout_mismatch`);
  * `captured.sm` is an arch that cubin can load on (`arch_mismatch`, by
    `run.arch_accepts` and the three-way `cubin_arch` of §8.8);
  * the record's own subject is the request's (`subject_mismatch`), and the
    shared validator's codes pass through by name.
* **Store:**
  * `<workdir>/<name>/launches/<id>.json`, the record's canonical JSON
    (`launch_schema.canonical_json`), where the id is the first 12 hex digits
    of its sha256 (`launch_schema.record_id`), so a repeat is
    `unchanged: true` (no row, no event); its content files go under
    `launches/<id>/launch/<n>.bin`;
  * one row appended to `import.json` `launches[]`. `import.json` also keeps
    `cubins` (every cubin sha the artifact imported, with its version id:
    what `unknown_cubin` checks) and `kernels` (`{symbol, name}`), across
    re-imports;
  * an event `{kind: "launch", name, launch_id, cubin_sha256, current, gpu,
    sm, at}` in `import_events.jsonl`, so a following page enables Run.
* **The artifact** gains `import.launches: [{id, symbol, cubin_sha256, grid,
  block, smem_dynamic, cluster, gpu, sm, captured_at, host}]`, newest first.
  The artifact FILE is never rewritten for a launch: a launch is not a new
  version, and writing it into the file would change the artifact's content
  identity (a compare would freeze a new version of the same cubin). The
  readers add it from `import.json`: the `/data/<name>.json` route (its ETag
  names the launches) and `/api/artifact_slice`
  (`import_ops.overlay_launches`).
* **The inbox** (`KSCOPE_IMPORT_INBOX`) also takes the dir sink's launch
  directories (`<subject>.<sha12>.launch.<id12>/`: `launch.json` and
  `launch/<n>.bin`, no `bundle.json`) through this op, after the bundles of
  the same scan; `not_imported` is retried while the bundle is on its way.

### 8.5 The plan: `[param_bytes]`

Plan generation for an import with a launch writes, for example (the real
gpumode dense GEMM):

```toml
# CUDA Explorer plan for imp__gpumode.gemm_top2_sam.mnkl_dynamic · kernel_cutlass_kernel_…
# Replays the launch captured 2026-01-01 19:28Z on modal NVIDIA B200 (sm_100a, cupti):
# its 972-byte parameter buffer as captured, 5 address fields re-pointed at the buffers below.
grid = [1, 112, 1]
block = [192, 1, 1]
smem = 226304
cluster = [1, 4, 1]     # captured; the run gives the cubin these cluster dims (§8.7)
atol = 0
rtol = 0                # the reference is this cubin's own output: bit-exact
outputs = ["c"]
readback = { c = 917504 }

[buffers]               # one per allocation the parameters point into
a   = { dtype = "uint8", fill = "e2m1_uniform", n = 131072, fast = true }  # data[0] float4_e2m1fn_x2 read
b   = { dtype = "uint8", fill = "e2m1_uniform", n = 7340032, fast = true }  # data[1] float4_e2m1fn_x2 read
sfa = { dtype = "uint8", fill = "e4m3_uniform", n = 16384, fast = true }  # data[4] float8_e4m3fn read
sfb = { dtype = "uint8", fill = "e4m3_uniform", n = 917504, fast = true }  # data[5] float8_e4m3fn read
c   = { dtype = "float16", fill = "randn", n = 917504, fast = true }  # data[6] float16 written

[param_bytes]           # the kernel's whole parameter buffer, as captured
launch = "ab4df300fabb"
patches = [
  { at = 64, buffer = "a" },  # CUtensorMap 0: global address
  { at = 256, buffer = "b" },  # CUtensorMap 1: global address
  { at = 448, buffer = "sfa" },  # CUtensorMap 2: global address
  { at = 640, buffer = "sfb" },  # CUtensorMap 3: global address
  { at = 832, buffer = "c" },  # CUtensorMap 4: global address
]
```

(This is the generator's output for that launch, verbatim but for the long
symbol. Top-level keys come before the first table: in TOML, a key after
`[param_bytes]` belongs to it.)

**Grammar** (`plan_eval`: `PLAN_KEYS` gains `param_bytes` and `cluster`):

* **One or the other:** a plan has `[args]` or `[param_bytes]`, never both
  (`param_bytes_with_args`; an empty `[args]` table binds nothing and is
  allowed). `[param_bytes]` takes `launch`, `patches` and the optional
  `not_pointer_tables`, a closed set (`unknown_key`). A patch takes `at`,
  `buffer` and `offset`. **An omitted `offset` means the captured offset of
  that site, not 0.** The generator writes every non-zero offset out, a
  packed member's offset included. The Python plan returns the same
  `param_bytes` and `cluster` keys. A kernel that is not an import has no
  launch to replay (`param_bytes_not_import`).
* **Geometry:** `grid`, `block` and `smem` default to the launch's captured
  ones (a note says so). A plan that states one must state the captured
  value (`launch_geometry_mismatch`): the parameter buffer's shapes and the
  grid come from one launch, and a plan whose `launch` changed while its grid
  did not would run one launch's bytes on another's geometry. The run holds
  the EFFECTIVE launch to the same rule, so a request's own `grid`,
  `block`, `shmem` or `cooperative` cannot change it either.
* **No address at all:** a launch whose parameters hold only scalars (no
  patch) replays its bytes as they are: no `[buffers]`, an empty `patches`.
* **`launch`** names a stored launch of this artifact (`unknown_launch`). It
  must have been captured on the artifact's **current base cubin**
  (`launch.cubin_sha256 == ` the base cubin's sha256), else `plan_stale`. A
  SASS edit is a patch on that base, so it keeps its launch. A rebuild is a
  new base: its grid, block, smem or cluster may no longer fit, so it needs
  its own capture. The capture's `first` policy records one per cubin sha, so
  a rebuild that runs gets a fresh launch. As a second guard, the layout
  (symbol and `params`) must equal the dispatched cubin's `KPARAM_INFO`, and
  the launch must be of the plan's kernel (`launch_other_kernel`). A run
  checks all of it again against the artifact as it is then (a rebuild keeps
  the plan file fresh): the launch still stored, still of the current base
  (`plan_stale`), the same bytes, and the layout of every cubin that runs,
  a compare's side 0 included (`param_layout_mismatch`).
* **`not_pointer_tables = ["b", …]`** acknowledges `pointer_tables` hits in
  the named buffers (the record's buffer names) as coincidences. The user
  writes this after checking; the generator never does. A name the record
  does not list as a pointer table is refused (`bad_param_bytes`), never
  ignored.
* **`patches`:**
  * `at` must be one of the launch's own patch sites (`patch_site_unknown`),
    so a plan can re-point an address but never overwrite a DSL scalar;
  * every captured site must be bound (`patch_unbound`), once
    (`patch_duplicate`);
  * `buffer` names a `[buffers]` entry (`patch_buffer_unknown`);
  * that buffer must hold the captured allocation around the site: at least
    the captured reach `buffer.bytes - offset` from the plan's offset, and
    at least the captured `offset` bytes before it, so the plan's offset is
    never below the captured one (`buffer_too_small`);
  * `(member offset + offset) % align == 0` (`patch_misaligned`). Worker
    buffers are 256-aligned (`kernelbox._worker_proto._ARENA_ALIGN`), so this keeps the
    replayed address congruent to the captured one modulo `align` (F2),
    which also keeps Triton's divisibility specialisations and CuTe's
    `assumed_align` true.
* **`[buffers]`:**
  * an entry that a `[param_bytes]` patch names counts as used; §1.7's "no map
    reads it" refusal learns this;
  * at most 15 buffers after packing: 16 worker buffers, one kept for a tool's
    buffer (ktime, SASS trace);
  * all byte caps are the usual ones.
* **`cluster = [x, y, z]`** is the captured cluster, and the default when
  the plan omits it; §8.7 covers how it reaches the GPU. `[1, 1, 1]` means
  no cluster. A plan may state another (a note says so); the grid must be a multiple of it
  (`cluster_grid`), at most 16 CTAs (`bad_cluster`). `cooperative = true` is
  refused next to `[param_bytes]` in v1 (`cooperative_param_bytes`), and so
  is a launch captured as cooperative: the driver refuses the param-buffer
  ABI for cooperative kernels. The attributes a replay drops or refuses
  (§8.7's table) are notes or refusals of the evaluation (`bad_attr`).
* **`resolved.json`** keeps a `param_bytes` row `{launch, size, bytes_b64,
  symbol, cubin_sha256, params, patches: [{at, buffer, offset, kind, align,
  reach, captured_buffer, captured_offset}]}` and the `cluster`, so a run
  needs nothing but the resolved plan.

**Generation** (`plan_ops`, from the newest launch of the current base
cubin, or the stored launch `plan_generate {launch: <id12>}` names, which must
be of that build and kernel: `unknown_launch` / `plan_stale` otherwise; one
launch per problem shape, `KSCOPE_LAUNCH=all`, is then one plan each):

* **Fills by captured dtype:**

  | Captured dtype | Fill |
  |---|---|
  | float16/bfloat16/float32/float64 | `randn`, `fast` |
  | `float4_e2m1fn_x2` | uint8 `e2m1_uniform` |
  | `float8_e4m3fn` | uint8 `e4m3_randn` with `cols` = the captured shape's last dim when it tiles the bytes, else `e4m3_uniform` (a pool: `e4m3_uniform`) |
  | `float8_e5m2` | `e5m2` |
  | `float8_e8m0fnu` | `ue8m0` |
  | integers with shipped content | the captured bytes, an h5 binding to `<stem>.launch_<id>.h5` beside the plan, where `<stem>` is the function's stem and never a plan name; the generator only names the file, because a plan read writes nothing, and every save of the kernel's plans writes each missing one (`plan_import.py:write_launch_contents`) |
  | integers without content | `zero`, with a comment: "structure data (indices, offsets): bind the real values" |
  | unknown | `randbytes` |
  | `written` buffers | the recipe of their dtype (above), never `zero`; a written integer buffer without content is uint8 `randbytes` |

  Fills never need the DSL's numerics, because both sides of a compare get
  the same bytes. A written buffer gets random bytes too, because `written`
  may mean read-modify-write (§8.2). Random initial content makes a SASS edit
  that breaks the read show up in the compare; zeros would hide it.
* **Outputs** are every `written` or `unknown` buffer.
* **Readback and compare:**
  * The generated plan sets `readback` to each output's full element count
    while all outputs, on both compare sides, fit the result-leg budget
    (`abi.py:readback_total_bytes`, 64 MiB, or 8 MiB behind Modal's web front: the binding cap
    of an unpacked buffer's readback today).
  * A bigger output reads back a leading window (`KSCOPE_READBACK_ELEMS`) and
    is compared by the worker's digest of the whole buffer (the return
    block's `sha256`, computed before any cap) on both sides, plus the
    window for the first differences.
  * Each compared buffer says which it used (`compared: "full" |
    "digest+window" | "window"`). Equal digests are bit-identity, NaNs
    included (a value compare calls NaN unequal to itself); a digest that
    differs past an agreeing window is `differs_beyond_window`, with its
    count unknown and never within tolerance; a digest that differs where
    the window differs too leaves the tail unverified (`tail_unverified`,
    never within tolerance). Only a 64-hex sha of the buffer's own byte
    count is evidence. A replay's run never calls a whole buffer identical
    from a window alone: with no digest it is `identical: false`,
    `unverified_beyond_window`. And a replay's zero tolerance is
    bit-exactness: `-0.0` against `+0.0`, or two NaN payloads, are within no
    tolerance there (outside a replay the value rule stands).
* **Packing:** more than 15 buffers are packed into one `[buffers]` entry
  (`pool<k>`) per role: the argument path with its group index removed (the
  bracketed index whose wildcard leaves the fewest distinct paths), else by
  (dtype, fill) when that still gives more than 15. Members sit at
  256-aligned offsets, which go into the patches' `offset`, and each pool has
  one recipe (its members' recipe when they share one, else `randbytes`).
  Members with shipped content keep their own entries, and a pool's name
  never takes a captured buffer's. More than 15 entries
  after both rules is `too_many_buffers`. This is §1.7's "several tensors in
  one buffer", which nothing ships. It was proven on the group GEMM: 40
  allocations in 3 pools, bit-exact.
* **Refusals:** a launch with `unresolved` entries gets no plan
  (`unmapped_pointer`, naming each site). One with `pointer_tables` entries
  gets a plan that refuses to run (`pointer_table`, naming each buffer and its
  first hits) until `not_pointer_tables` covers them.

**The signature seam.** For `origin: "import"`, `serve_entry_args` stops
404-ing. Its entry comes from the import's kernels (`import.json` `kernels`:
a symbol, or the DSL's `name` that names exactly one), with `KPARAM_INFO`
read from the cubin. The signature is empty; the verbs that replay a
launch get it (`run.IMPORT_VERBS_LIVE`: run, ktime, SASS trace and profile,
§8.8), and any other stage refuses in words (`imported_verb_unsupported`).
With a `[param_bytes]` plan, `args_spec` holds:

* the `[buffers]` rows, as hidden rows;
* one row `{kind: "param_bytes", size, bytes_b64, patches, launch, symbol,
  cubin_sha256, params}`, last, each patch's `buffer` the index of its row.

`sasspatch._validate_args_spec` learns that row kind and re-checks every rule
above against the final sizes: one row, no parameter-producing row before it
(a tool may append one after it), sites 8-aligned, in bounds and disjoint,
alignment, reach, and at most 64 expanded step params, a tool's appended
pointer included (`param_rows_over_cap`, §8.6).
Without a plan, a run refuses with `imported_needs_launch`: "capture a launch
(kscope_capture, KSCOPE_LAUNCH)", and its hint names the stored launches of
this build when there are some (then: generate the plan). A dry run answers
with an `import` block saying what a run would need. It no longer says
"POST /api/recompile first".

### 8.6 KernelBox: no new param kind

`mcp_exec.build_run_item` expands the `param_bytes` row into step params of
the kinds every deployed worker already has:

```
[{"bytes": b64(blob[0:64])}, {"ptr": "output", "idx": 0},
 {"bytes": b64(blob[72:256])}, {"ptr": "output", "idx": 1, "offset": o}, …,
 {"bytes": b64(blob[840:972])}]
```

* **The layout comes out exact.** `build_param_buffer` copies `bytes`
  verbatim without padding, and puts a pointer at 8-byte alignment. Every
  patch site is 8-aligned and the gap before it ends there, so the packed
  buffer is the patched blob byte for byte. The builder asserts
  `sum(gaps) + 8 × patches == size`.
* **Addresses resolve late.** The worker resolves `{ptr, idx, offset}` against
  its own VA at pack time, and `WorkerPtr` provenance survives a re-SETUP.
* **No map row, so no map limits.** No `tma_desc` row means the param-buffer
  ABI, so the 64-parameter kernelParams cap does not apply: the group GEMM
  has 84 parameters.
* **The step-params cap is the selected server's, advertised.** The
  expansion is one row per patch plus one per non-empty gap, so 64 rows is
  32 tensor maps (each map leaves a 120-byte gap) or 64 adjacent pointers.
  The worker's `validate_plan` allows 256 rows per step
  (`launch_plan.WORKER_MAX_STEP_PARAMS`), and the MCP server's own guard
  (`kernelbox/mcp/validate.py`, `MAX_PARAMS_PER_STEP`) is the worker's 256, advertised as
  `server_status` `capabilities.max_plan_step_params`. A step that takes
  the kernelParams path (a `tma_desc` param, or `cooperative`) is still
  held to 64 by `validate_plan`, which the MCP runs too.
  * **Plan evaluation** knows no boundary. It refuses an expansion past the
    worker's 256 in words (`param_rows_over_cap`).
  * **The run gate** (`sasspatch._validate_param_bytes`, at dispatch and on
    a dry run) re-checks it with a tool's appended pointer, against the
    selected server's advertised cap (`mcp_exec.step_params_cap`). A server
    without the key predates it and is held to 64, in words that name the
    redeploy; so is a boundary whose capabilities cannot be read. A launch
    of 64 rows or fewer needs no capability read. A cached answer below
    what the launch needs is asked again first, at most once a minute per
    endpoint.
  * **Profile** sends the rows as `profile_cubin` args, which every server
    that takes a byte image at all (`profile_cubin_param_bytes`) caps at
    256, so the profile gate holds them to 256 with no capability read.
  * **Cooperative** never pairs with `[param_bytes]` (the driver refuses
    the param-buffer ABI for cooperative kernels): plan evaluation, the
    serve and the item builder each refuse it (`cooperative_param_bytes`).
  * The dense GEMM (5 maps, 11 rows) and the two-group group GEMMs (10
    maps, 21 rows) fit every server; the eight-group group GEMMs (40 maps,
    81 rows) need a server that advertises the key.
* **Proven unchanged** on a dedicated RTX PRO 6000 (Triton TMA) and on a
  Modal B200 (the gpumode GEMM).
* **Nothing else needed:** no echo, no `WORKER_PROTOCOL_VERSION` change.
  The only capability is the cap above, and only a launch past 64 rows
  needs it.

Rejected: a dedicated `param_blob` kind (base64 plus patches, resolved like
`_TMADescBuilder`, with worker-side align and bound checks). It would give a
smaller wire and a second check. It would also cost a capability, an echo, and
MCP deploys on both boundaries, for nothing functional: CUDA Explorer already
proves align and bounds before dispatch, and a worker VA is 256-aligned by
construction. Reconsider it only if a launch needs more than 127 patches
(the worker's 256 rows, once the MCP guard allows them).

Despite an old KernelBox comment saying "TMA descriptors … can't ride
CU_LAUNCH_PARAM_BUFFER_POINTER", they can (F5). `tma_desc` may keep its
kernelParams path; nothing requires it.

**Profile.**
`ncu_profile@1` names buffers, not output indices, so its spelling of the
same expansion is `[{"bytes": b64}, {"ptr": "<buffer name>", "offset": o},
…]`; a buffer name alone is still a pointer at offset 0.

* **Capability** `profile_cubin_param_bytes`. Profile needs it: a server
  without it refuses the rows by name.
* **One check, both sides:** `kernelbox.ncu_run.check_param_rows` runs in the
  MCP validator and again on the worker. It refuses:
  * a list with a `bytes` row in which any row would need alignment padding
    (the packer would shift the rest of the image);
  * a ptr row whose buffer is not declared;
  * `offset` outside `[0, buffer bytes]` (one past the end is allowed:
    reach 0);
  * an image over 32,764 bytes, or over 256 rows.
* **Echo:** `report.param_image = {size, ptrs, bytes_rows}`. The server
  fails a success without the echo, or with a different one
  (`ParamImageNotConfirmed`).
* **Scope:** setup steps take the same rows, checked before dispatch and
  not echoed.
* **Caps:** `profile_cubin` args are capped at 256 rows (was 64); a byte
  image has no `tma_desc` row, so no kernelParams cap applies.
* **L6 wiring (built, §8.8):** `profile_request._args_spec_to_ncu` expands the
  `param_bytes` row the way `mcp_exec.build_run_item` does, naming each
  patch's buffer, and checks `report.param_image` against the launch's
  `size` and address count. The worker echoes an image only when the args
  hold a `{"bytes"}` row: a captured buffer of address fields alone (no gap)
  goes out as plain pointer rows, packed one after another from byte 0, and
  needs no echo.

### 8.7 Cluster and the other launch attributes

The worker launches a cluster only when the cubin requires one (F7). So a run
gives the dispatched cubin compile-time cluster dims:

```
cuda-edit cluster-dims <in.cubin> <kernel> <x> <y> <z> <out.cubin>
```

It appends `EIATTR_EXPLICIT_CLUSTER` (0x3e) and `EIATTR_CTA_PER_CLUSTER`
(0x3d, x y z) to `.nv.info.<kernel>` and, when the cubin has one, to its
Mercury copy `.nv.merc.nv.info.<kernel>`, because `nvcc` writes them in both
for `__cluster_dims__` (the regcount and param-append edits keep that copy in
step the same way). Each grown section's data moves to the end of the file;
nothing else shifts and the SASS is untouched. The worker's
`launch_maybe_cluster` then launches the cluster, and opts into sizes over 8.

* **Output:** one stdout line, `cluster-dims@1 {"kernel", "cluster": [x, y,
  z], "was": null | [x, y, z], "unchanged": bool, "sections": [...]}`. The
  dims the kernel already declares give `unchanged: true` and the input's
  bytes, so a caller may inject unconditionally.
* **Refusals** exit 1, write nothing, and start stderr with
  `error: <code>:`. `cluster_conflict`: a different `CTA_PER_CLUSTER`, an
  `EXPLICIT_CLUSTER` with no dims, or a `MAX_CLUSTER_RANK` below `x*y*z`.
  `bad_cluster`: a zero dim, more than 16 CTAs, or an arch below sm_90. The
  rest (`no_such_kernel`, `not_an_entry`, `corrupt_nv_info`, ...) are in
  `cudaparsers/EDITING.md` §6d.

* **Where:** `build_run_item`, the last mutation before the bytes leave,
  keyed by `launch["cluster"]` (the plan's `cluster`, which the run puts on
  its launch). The same place covers the base, SASS-edited and instrumented
  cubins alike. The code is `lineinfo_split/cubin_cluster.py`: cuda-edit
  `cluster-dims` is the only editor in the dispatch path, and a serve whose
  cuda-edit lacks the subcommand refuses (`cluster_inject`). A second,
  independent edit (`cubin_cluster.oracle_inject`) serves only as the tests'
  oracle. Before dispatch the OUTPUT is checked,
  never the editor's word: nothing differs from the input but the two
  records in the copies of the kernel's info section that lack them (below,
  "Which bytes are gated"). Every copy decides: dims the cubin already
  requires in every copy dispatch the cubin as it is, a copy that names
  other dims, or more than one cluster, refuses (`cluster_conflict`), a
  `CTA_PER_CLUSTER` record that is not a 12-byte SVAL refuses
  (`corrupt_nv_info`, as cuda-edit does), and only a copy that lacks the
  dims grows.
* **What is recorded:** each executed side of the run record
  (`run.cubins.executed`, or `original`/`patched` in a compare) keeps
  `cluster_injected: [x, y, z]`, `cluster_injected_by: "cuda-edit"` and
  `dispatched_sha256`, and `run.cluster_injected` the dims. `sha256` (and
  `RunResult.cubin_sha256`) stays the artifact's own cubin, which is the
  run's identity for the patch stack, the version and a pending apply's
  drift check; the worker's identity record is checked against the
  dispatched sha. The artifact's own cubin is never rewritten.
* **Which bytes are gated.** Every surface dispatches only the bytes its
  gate passed. A verb reads the cubin ONCE:
  the base through `run.judged_base_bytes`, held to the sha the gate
  judged (the artifact's `import.cubin_sha256`), or a SASS edit through
  `run.recorded_cubin_bytes`, held to its patch record's `sha256`; any
  other bytes refuse (`build_unfinished`, `patch_cubin_changed`). Those
  gated bytes, and nothing read later, feed three steps:
  1. the `[param_bytes]` checks. The plan's launch must be of the judged
     base (`plan_stale` otherwise: the import writes the artifact before
     `import.json`, so a re-import cut off between the two passes the gate
     with the new cubin while the record still names the old one). The
     captured `KPARAM_INFO` layout is checked on the gated bytes: in
     `import_verbs.param_bytes_row` for ktime, the SASS trace and profile,
     and again on each side's bytes just before a run or compare dispatches
     (`import_verbs.dispatched_layout_refusal`);
  2. the cluster edit, `cuda-edit cluster-dims` of exactly the gated bytes;
  3. the dispatch of its output.

  The dispatched bytes are therefore a deterministic function of the gated
  bytes and the dims, and `cubin_cluster.check_injected` holds the output to
  that before anything leaves. Every byte of the gated image is unchanged
  at its offset, except the `sh_offset` and `sh_size` fields of the section
  headers of the copies that grow: `.nv.info.<kernel>` and its Mercury copy,
  less a copy that already requires the dims (cuda-edit leaves that one as
  it is). That covers the ELF header, the program headers, every other
  section header and every section's bytes, the SASS among them. Each copy
  that grows is its old data followed by exactly `EXPLICIT_CLUSTER` then
  `CTA_PER_CLUSTER x y z` (`cubin_cluster.cluster_records`), placed in the
  appended tail. The tail holds nothing else but zero padding. Anything more refuses
  (`cluster_inject`). The record names both: `sha256` is the gated bytes,
  `dispatched_sha256` the edit's output. ktime instruments the edited
  bytes, so every shard is a function of the gated bytes too. The tests swap
  the base right after the gate (run, compare, profile, ktime, SASS trace)
  and a SASS edit's cubin after its verification. They run the cluster dispatch against an
  injection of the gated bytes, with the check's negative controls. It
  cuts a re-import off before its record, and feeds a layout by fiat at the
  gated read. Each case has its positive control.
* **Validation:** `sasspatch._validate_launch` learns `cluster`
  (`sasspatch.cluster_launch_error`), and the run checks the plan's cluster
  against the resolved grid before anything else.
* **Refusals:**
  * the cubin already requires a different cluster (`cluster_conflict`).
    Plan evaluation refuses it too, when a `[param_bytes]` plan states a
    `cluster` the base cubin does not compile in (`import_plan_context`
    reads its `CTA_PER_CLUSTER` per symbol): `cluster = [1, 1, 1]` means no
    cluster to the run, which would never inject and would still launch the
    compiled cluster while recording none (cuTile's compiled (2,1,1));
  * the grid is not a multiple of the cluster (`cluster_grid`);
  * more than 16 CTAs, or not three ints >= 1 (`bad_cluster`).
* **Why not the worker:** that would need a protocol v10.
  `worker_config_t` has one free `u32`, and the header forbids an unversioned
  wire change. Injection works with the unchanged worker on both boundaries
 .
* **The cost:** the dispatched bytes differ from the imported ones in two
  `.nv.info` records. The run says so (`cluster_injected`).

Attribute vocabulary of the launch record:

| Attribute | Replay |
|---|---|
| `cluster_dim` | honoured by injection |
| `cooperative` = 1 | refused in v1 (`cooperative_param_bytes`) |
| `programmatic_stream_serialization` = 1 | dropped, with a note in the plan: a single replayed launch has no predecessor, so `griddepcontrol.wait` returns at once |
| `cluster_scheduling_policy`, `priority`, `mem_sync_domain(_map)`, `preferred_smem_carveout`, `access_policy_window`, `portable_cluster_size_mode`, `nvlink_util_centric_scheduling` | dropped, with a note: timing hints, and both compare sides drop them. The note names the plan key that sets the policy, the window or the size mode ([LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.5c) |
| `preferred_cluster_dim` | replayed as the plan's `preferred_cluster`, unless the plan states its own; one that is not a multiple of `cluster_dim` is refused |
| `launch_completion_event`, `programmatic_event`, `device_updatable_kernel_node`, unknown ids | refused |
| `cooperative` = 0, `programmatic_stream_serialization` = 0 | ignored: CuTe DSL writes them explicitly |

### 8.8 The verbs and the seams

* **run** (`/api/sassrun`, `project_run`):
  * **Signature:** the seam of §8.5, then the expansion of §8.6.
  * **Compare:** side 0 is the imported base cubin, side 1 the pending or
    patched one. Both get the same bytes and the same cluster injection.
  * **Tolerance:** `atol = rtol = 0` by default.
* **Picking the GPU: `run.cubin_arch` becomes three-way.**
  * **Today:** `_cubin_arch_specific` collapses "no `.nv.compat` accelerator
    attribute" into "plain". A cutlass-dsl 4.5.2 cubin therefore reads as
    `sm_100` and can be sent to a B300, where it fails to load.
    `one_off_run._check_cubin_arch` on the worker ignores the suffix, so the
    load fails as a bare status.
  * **Fix (built):** `_cubin_arch_specific` answers True/False/None, and
    on None `cubin_arch` reads the `-arch` the compiler recorded for the
    cubin's SM. This is `_cubin_arch_ok`'s rule, so import and preflight
    agree. A cubin with neither (an nvcc sm_89 build) is plain, as before.
  * **Result:** sm_100a goes only to B200, sm_103a to B300, and sm_120a to
    an sm_120 board.
* **bench / time:** the run item plus `benchmark`; nothing new. A kernel with
  persistent state (atomic counters, semaphores, a tensormap workspace it
  reads before writing) can drift over repeated launches.
* **The seam:** ktime, SASS trace and profile take the
  run's steps from `serve/import_verbs.py`, in the run's order:
  `plan_rows` after `serve_entry_args` (no `[param_bytes]` plan:
  `imported_needs_launch`, the run's words and hint; the plan's
  `[buffers]` rows join the spec as hidden buffers), `plan_cluster`, and
  `param_bytes_row` once every buffer size is final
  (`run.apply_plan_param_bytes`: the launch still stored and of the current
  base, the same bytes, the layout of the cubin that runs, the captured
  geometry, no cooperative launch). `param_bytes_row` takes the verb's gated
  bytes and the gate's judged sha, never a path (§8.7 "Which bytes are
  gated"). Each reply and record names the replayed launch
  (`param_bytes`).
* **profile:** `ncu_profile@1` has its own argument grammar
  (`ncu_run._check_args`: buffer name, int, float, `{scalar, value}`).
  * **KernelBox change:** it accepts
    `{"bytes": b64}` and `{"ptr": name, "offset": n}` (§8.6 "Profile"),
    under the capability `profile_cubin_param_bytes`.
  * **The args:** `{"bytes"}` gaps and `{"ptr": "b<pi>", "offset": n}`
    sites (`import_verbs.ncu_param_rows`); the `[buffers]` rows are ncu
    buffers and never an argument by name. The run's row gate
    (`sasspatch._validate_param_bytes`) runs first, since a profile never
    goes through `build_run_item`.
  * **Refusals:** a server without the capability refuses before any GPU
    (409, `stage: capability`, `profile_param_bytes_unsupported`; one forced
    re-probe of a cached "no"). An echo that does not confirm the image is
    `param_image_not_confirmed` (stage `profile-echo`), and nothing is
    stored.
  * **Cluster:** the NCU child launches through the worker's launch path, so
    the profiled bytes get the plan's cluster injected, as a run's do
    (`cubin_cluster.for_dispatch`); the record keeps the artifact's sha and
    names `cluster_injected` and `dispatched_sha256`. NCU reports
    `launch__cluster_dim_x` 2 for a kernel with the captured (2,1,1), and 0
    with the plan's `cluster = [1, 1, 1]`.
  * **Compare key:** `profile_diff.args_signature` names the launch and a
    digest of its bytes, so two profiles of different launches never share
    a key.
* **sass_trace / ktime:**
  * **Their extra parameter:** they `cuda-edit param-append` one pointer
    parameter and add a buffer row after the `param_bytes` row. The
    dispatch packs that `{ptr}` at `align8(size)`, which must be where
    param-append put it. **Asserted** on the instrumented cubin itself
    before every dispatch (`ktime.driver.check_param_bytes_slot`: its last
    `KPARAM_INFO` record is an 8-byte parameter at `align8(size)`, the block
    ends right after it, the records before it are the captured layout, and
    the `c[0x0]` address the emitted SASS reads is `PARAM_CBANK` base +
    `align8(size)`); ktime shards, the duration shard, hang, the trace and
    crash mode. A mismatch is `ktime_param_append_unsupported` (the trace's
    `sasstrace_param_append_unsupported`).
  * **Triton pointers:** Triton declares every pointer `.ptr .global`, which
    ptxas records as address space 4 in `KPARAM_INFO`; `cuda-edit
    param-append` now accepts that space (existing records are copied
    verbatim). A kernel param-append cannot extend (cuTile: no
    `KPARAM_INFO` records) refuses with the append's own code, no longer
    `ktime_sched_verify`.
  * **Tensor maps:** a `[param_bytes]` plan carries its maps as captured
    bytes with address sites, never `tma_desc` bindings, and ktime and the
    SASS trace instrument SASS without touching TMA. (A compiled kernel's
    `CUtensorMap` parameters bind from its plan in every verb, LAUNCH_PLAN.md
    §1.7.)
  * **Cluster:** they read the plan's `cluster`. ktime plans against the
    cubin with the plan's dims injected (the bytes the dispatch sends), so
    the ring's refusals for a cluster launch read a plan cluster as they read a compiled-in
    one, and every shard launches the cluster. The SASS trace does the same:
    it is built from and launches the cubin with the plan's dims injected,
    and a kernel compiled for another cluster refuses `cluster_conflict`.
  * **l2_start warm:** `mcp_exec.kernel_param_count` counts a `param_bytes`
    row's expanded step params, so the warm step launches the whole captured
    buffer.
  * **Arch:** every arch ktime and the SASS trace take.
* **SASS edit, then run:** the editor's after-apply verb is enabled once the
  artifact has a launch.
* **UI** (`webui/importview.js`, `launchpane.js`, `sasseditor.js`,
  `serve/import_plan_view.py`):
  * **When a kernel can run.** `KImport.canRun(fn)` is true once
    `import.launches` holds a launch of the artifact's CURRENT build
    (`cubin_sha256 == import.cubin_sha256`) of that kernel (by symbol, or
    the DSL name that names one). A launch of an earlier build cannot drive
    a plan (§8.5), so it does not count.
  * **The verbs.** Build is never offered. Before such a launch every verb is
    blocked with what it needs (`KImport.need`): "a captured launch — run
    the DSL program once with the capture on (…, KSCOPE_LAUNCH=first)", or
    "a launch of this build — the stored launches were captured on an
    earlier build". After it, only the verbs in `GET /api/status`
    `ui.import_verbs` go: the pane verbs whose engine is in
    `run.IMPORT_VERBS_LIVE` (`run`, ktime, SASS trace and profile; `time`
    is the run engine timed): run, time, SASS trace, profile and ktime. The
    rest (CUDA trace) say "a <verb> that replays a captured launch — …
    only run, time, SASS trace, profile and timeline replay today", the
    list being `ui.import_verbs` by label. Code that wires a verb in adds it to
    `IMPORT_VERBS_LIVE` and the page follows.
  * **Following.** With `import.follow` on, a `launch` event for the kernel
    on screen adds the launch to `import.launches` in place (a launch is not
    a new version; nothing reloads), shows "launch captured … this kernel
    can run now", and fires `kscope:import-changed`. A rebuild fires it too.
    The launch pane then reads the plan again (the generated default, or the
    saved plan's freshness), and the SASS editor repaints its after-apply.
  * **The SASS editor's after-apply** offers `stop` plus the import verbs
    once the kernel can run (`ui.import_verbs`; `run` and `time` compare
    the imported base against the applied bytes on one captured launch); before
    that it stays on `stop`.
  * **The Plan tab's replay view** (`#lxImport`, above the plan editor, read
    only; the plan text stays the one thing to edit). The plan read
    (`POST /api/plan`, and `plan_generate {write}`) of an imported kernel
    carries an `import` block (`serve/import_plan_view.py`):
    `{symbol, base_cubin_sha256, launches, of_this_build, newest,
    plan_launch, launch: {id, symbol, cubin_sha256, current, captured: {at,
    host, gpu, sm, via, api, driver}, grid, block, smem_dynamic, cluster,
    size, params, notes, refused?}, sites: [{at, kind, map?, param,
    param_offset, buffer, offset, align, bytes, arg?, dtype?, role?, shape?,
    bound?: {buffer, offset}}], pointer_tables: [{buffer, hits, first}],
    acked, unresolved, cluster: {captured, plan}, stale}`. A TOML plan's
    `[param_bytes]` and `cluster` are read from its text, a Python plan's
    from its evaluation. The tab shows:
    * the launch the plan replays (id, capture time, host, GPU, SM, grid,
      block, smem, cluster, how it was captured) and its buffer size;
    * one row per address site: its byte offset, `pointer` or `CUtensorMap k
      address`, its parameter (the bundle's KPARAM name from
      `import.kernels[].params`, else `param k +off`), the captured
      allocation (name, argument, dtype, role), what the plan binds it to
      (buffer + offset, an omitted offset being the captured one; `unbound`
      otherwise) and the captured alignment;
    * the cluster, captured, or the plan's own when it states another;
    * each pointer table with its hits and first offsets, a checkbox per
      table, and [save acknowledgement], which writes
      `not_pointer_tables = [...]` into the TOML plan's `[param_bytes]`
      (replacing the line, or removing it when none is ticked) and saves it
      through the ordinary save and evaluation; a Python plan is told to
      list them by hand;
    * unmapped pointers, and the attribute notes of §8.7.
  * **A stale plan** (`stale: {code, why, fix, action}`) is the evaluation's
    and the run's own freshness rule answered hermetically, for a SAVED plan
    only: `unknown_launch` (the launch is gone), `launch_other_kernel`,
    `plan_stale` (captured on an earlier base cubin, or another layout). The
    tab shows why and what to do: with a launch of this build stored,
    [reset plan] regenerates from the newest (`action: "regenerate"`);
    without one, capture a launch of this build (`action: "capture"`). Run
    and time are blocked meanwhile ("a fresh plan — <why>; <fix>"), and the
    plan line reads "stale — the kernel was rebuilt since its launch was
    captured".
  * With no launch at all the tab's empty state says the same as the verbs
    (the plan read's `generate_code` is `imported_needs_launch`).

### 8.9 The gpumode kernels

* **A B200 is needed to capture them.** They are sm_100a only, and neither
  shortcut works:
  * a GPU-less box cannot encode a map (F4);
  * on another GPU their module does not load, even under capture (F6).
* **Rejected: building the parameter bytes from the known layout with our own
  encoding.** It re-derives the host's TMA geometry, so it is not faithful.
* **Rejected, for now: KernelBox's `run_harness@1`.** Its image (torch 2.12
  cu132, numpy, h5py, cuda-python) has no cutlass-dsl, and the container is
  network-blocked. There is no DSL-versioned hardened capture image.
* **The cheapest faithful path:** run the submission once on a B200 with the
  capture on:
  * a small standalone Modal app (image: torch cu130 plus
    `nvidia-cutlass-dsl==4.5.2`, the submission, the task's `reference.py`)
    records one `custom_kernel(data)` launch of each benchmark shape (the
    first call's; a second call's when the first recorded nothing, as for
    a new build whose symbol an earlier build shares, §8.2) and ships
    bundle and launch through the HTTP sink, or writes them with the dir
    sink;
  * measured at about 30 s of one B200 for both submissions, compile included.
    The same pattern for a Triton kernel is `capture/examples/triton_vadd_modal.py`.
* **What the captures hold:**

  | Kernel | Grid | Block | Dynamic smem | Cluster | Parameters | Maps |
  |---|---|---|---|---|---|---|
  | `gemm_top2_sam` | (1,112,1) | 192 | 226,304 | (1,4,1) | 12 parameters, 972 B | 5 |
  | `groupgemm_top2_guaguabear` k7168/n4096/g8 | (2,1,64) | 192 | 228,352 | (2,1,1) | 84 parameters, 6,732 B | 40 |

  In both, every pointer is a map address. There are no plain pointers and no
  unresolved words. The group GEMM needs packing: 40 allocations; its B pool
  (8 B tensors plus their scales) is 132 MB, which a recipe fill handles and
  a value-carrying binding (64 Mi elements) cannot. Its eight-group shapes
  expand into 81 step params, which a server older than
  `max_plan_step_params` refuses (§8.6: `param_rows_over_cap`); the
  two-group shapes run everywhere.
* **The whole product path is proven for the dense GEMM:**
  * the captured bytes, in the §8.6 wire;
  * the §8.7 cluster injection;
  * the captured inputs;
  * the Modal MCP boundary's `run_cubin@1` on a B200.

  The 1,835,008-byte output equals the kernel's own output in the user's
  process, bit for bit.
* **Recorded by the product:** both submissions ran at every benchmark shape
  on a B200, every output passed the task's `check_implementation`, and the
  cubins were byte-identical to their imports. All five
  subjects get a plan, and `k1536_n4096_g2` (10 maps, cluster (1,1,1)),
  compared against its own frozen version on a Modal B200, is identical.
* **The G=8 group GEMM runs through the MCP.** Its 84 kernel parameters
  expand to 81 step rows, which fit the worker's 256 that KernelBox's MCP
  guard advertises as `max_plan_step_params`, and CUDA Explorer's run gate
  reads it (§8.6).

## 9. The source-optional audit

These paths read a source today and must, for an imported artifact, either
work from the cubin or refuse in words (not 404 "POST /api/recompile first").
A refusal is `{ok: false, stage: "request", code: "imported_artifact",
error, hint}` and names the DSL and the verb (`import_ops.imported_refusal`).

| Reader | On an import |
|---|---|
| `/api/trace`, and its launch preview (`launch_preview._trace_kernels`) | refuses: it instruments and recompiles the source |
| `crossval` | refuses: it recompiles with value probes |
| `compile_advisor` | refuses: it runs nvcc on the stored source |
| `inline_sass_ref` | refuses: it recompiles the else-clauses |
| `sass_capture` | refuses: it infers the launch from the CUDA source |
| `recompile` over an `imp__` name (`artifact_name_guard`) | refuses |
| `launch_spec`'s source hint (`derived_kernels`) | answers, with a `why` naming the import |
| `_find_source`, `_artifact_known`, `_find_cubin` | None (no `source` in the index row), known, the base cubin |
| `versions._source_sha` / `capabilities` | every user file by path; `source_trace` and `source_recompilable` false; lineage `import` |
| `sass_diff` between import versions | works (nvdisasm on the stored cubins) |
| `sass_textedit` | works: dump, apply, a derived version with display paths |
| `/api/artifact_slice` | works |
| `/api/subjects` | lists the import with `origin`, `dsl`, `subject` and an `import` block |
| run, profile, ktime, sass_trace, plan ops | read the cubin, not the source (`_find_source` None is already their cubin-only path); they need a captured launch and a `[param_bytes]` plan (§8.5, §8.8). without them they refuse `imported_needs_launch` (§8.5) |

The UI's `deriveFiles`, `LiveEdit`, `editable()` and `.cu` assumptions are
the UI's part of this audit.

## 10. Tests

The shipped tests of this feature are in `extra-tests/kernelscope/`:
`test_capture_byte_buffers.py` and `test_capture_kept_out.py` cover what a
launch capture keeps (§8.2), and `test_public_import_state_gate.py` covers the
public serve's gate (§12). The section numbers on this page stay as they are,
because the code cites them.

## 11. Is an imported kernel's schedule verified?

A SASS edit reads `verified` only when the words it started from are verified
on this server ([SASS_EDIT.md](SASS_EDIT.md), "Is the edited schedule
verified?"). A native build's words are verified because this server's ptxas
wrote them. An imported cubin was built by the DSL's own ptxas, often on
another machine, so at import the serve checks whether this server's ptxas
makes the same code from the import's PTX (`lineinfo_split/import_verify.py`).
Rebuilding the PTX is not compiling DSL source (§0), because PTX is ptxas's
input.

1. If the verdict store already reads the imported bytes verified (the same
   bytes imported under another name, or built here), the import is verified
   at once, so the page and the edits agree.
2. The cubin's `.note.nv.tkinfo` note names the ptxas that built it, its
   version and its options. A cubin without one, or built by another tool,
   reads unverified.
3. The note comes from an uploaded file, so only these of its options reach
   ptxas, each in one spelling: `-arch` or `--gpu-name` (it must name the
   import's SM), `-O<n>` or `--opt-level`, `-lineinfo` or
   `--generate-line-info`, `-g` or `--device-debug`, `--fmad`,
   `--maxrregcount`, `-suppress-debug-info`, and `--regAllocOptLevel` with
   one digit. `-v` is dropped. Any other option makes the import unverified,
   and the reason names it. No input or output path ever comes from the
   note.
4. Every section but the null one must have a name, every name must appear
   once, and every `.text.<kernel>` section must hold code. A cubin with an
   unnamed section, a section named twice, or a kernel section of type
   NOBITS could show one ELF reader what another does not, or could not be
   matched to the rebuild, so it reads unverified ("its sections are
   malformed") before ptxas runs. Likewise each name must appear once in a
   symbol table, and a section symbol may be named only after its own
   section (a Mercury symbol table names `.nv.merc.debug_frame`'s symbol
   `.debug_frame`), or the cubin reads "its symbols are malformed", because
   a reference by that name could mean another symbol.
5. The PTX is the one the artifact shows (`ptx_source`: the bundle's, or the
   copy ptxas embeds in the cubin). cuTile's PTX ends in a Tile IR section
   that names a file the embedded copy leaves out, so ptxas refuses it. That
   section holds no code, so it is dropped first.
6. One of this deployment's ptxas builds rebuilds the PTX, picked by
   `import_verify.candidates`: the note's exact
   version, else the nearest newer patch of its release, else the next newer
   releases, from NVIDIA's shipped builds that take the arch (see "The shipped
   ptxas builds" below) and this server's own, the one `nvtools` runs; with
   none newer, or no version in the note, every build here newest first. A
   build that does not take the PTX gives way to the next. The answer names
   the build (`ptxas.used`) and the rule that picked it (`ptxas.rule`). The
   note only picks a build by its version and never names a path. The rebuild runs in a private
   directory under `<workdir>/<name>/`, each build within 120 s and all of
   them within 300 s. It tries the note's options first. Some DSLs pass
   options their notes leave out, so for those it then tries the note's
   options plus the DSL's: Triton 3.7 and 3.8 always pass
   `--regAllocOptLevel=2` (`triton/backends/nvidia/compiler.py`,
   `make_cubin`), which changes a matmul's code. ptxas does not always
   build the same words from the same PTX, so while the words or register
   counts differ it builds again, up to 8 times per option set. Any build
   that matches proves the words are this ptxas's output. When no build
   matches and the best one differs only in words or register counts under
   the same ptxas version, the result is not final, so a later check tries
   again; any other difference is final. One check builds at a time on a
   server: another waits for it up to 300 s, and its own 300 s start once it
   may build; one that waits longer reads "another import check was running"
   (not final).
7. The import and the rebuild are compared by default-deny. Everything must
   match:
   * the ELF header, apart from the offsets and counts that follow the
     layout;
   * the program headers: each segment's type, flags, addresses, sizes,
     alignment, and the sections it covers with their offsets in it;
   * every symbol: its name, value, size, type and binding, visibility
     flags, and the name of the section it points at;
   * every section, by name: its type, flags, address, size, alignment,
     entry size, link and info, and its bytes. Mercury's copies
     (`.nv.merc.*`, `.nv.capmerc.*`), which the driver can finalize code
     from, are compared like the rest.

   Section indices (in links and infos) are compared by the names of the
   sections they point at, and symbol indices (in relocations, `.nv.info`
   records, the call graph and a kernel section's info) by the whole symbol
   they point at, because two builds number them differently; the symbol
   table is compared symbol by symbol rather than byte by byte for the same
   reason. A section that differs only through a symbol it points at is
   reported as the symbol's difference.
   Only these sections may differ, and only when they are not loaded (no
   `SHF_ALLOC`) and have exactly the type, flags, link and info such a
   section has, so a forged one that the loader or the driver would act on
   is compared like the rest:
   * debug and line info: `.debug_*`, `.nv_debug_*` (the SASS and PTX line
     tables and the embedded PTX) and `.nv.tileir.debug_*`, of type
     PROGBITS with no link or info, and their `.nv.merc.` copies, because
     they describe the source and not what runs;
   * their relocation sections, only while each relocates the debug section
     its name says (a relocation section aimed at a loaded section is always
     compared);
   * `.note.nv.tkinfo`, the build note, a NOTE section, because it spells
     the options as they were typed;
   * `.shstrtab` and `.strtab`, string tables with no flags, link or info,
     because they only spell names, and every name is compared where a
     section, symbol or relocation uses it.

   * `.note.nv.cuinfo`, the toolkit note, a NOTE section that is not loaded
     and links nothing, because it only names the toolkit.

   Every other symbol is compared, the section symbols of these sections
   included; a symbol in `.note.nv.cuinfo` is left out with it.

   Three kernel attributes only describe the build, so they may differ too:
   the CUDA API version (0x37), the source language (0x66), and a pre-exit
   flag that says none is used (0x6d with value 0). A newer ptxas changes or adds
   these on kernels whose code older ones built the same. Every other attribute is compared, so the stack and shared
   memory sizes, barrier counts, parameter bank, launch bounds, cluster shape,
   code-offset tables and workaround flags must be ptxas's own, and one a later
   ptxas adds is compared until it is listed. `.nv.compat` is compared
   too, because its ISA class, tensormap, accelerator and Mercury ISA records
   decide which GPUs and drivers load the cubin.
8. On a match the rebuilt cubin is recorded in the verdict store as a
   compiler's own output (`record_compiled`, compiler "ptxas <version>,
   rebuilt from the import's PTX"), and then the imported bytes are recorded
   the same way. Each record must list exactly the import's kernels, words
   and register counts, or the imported bytes are marked unverified. The base
   and every checked edit of it then read exactly as a native build's do.

The reason names the first kind of difference, in a few words. It names the
two ptxas versions only when they differ: "built by ptxas 13.1; this
server's 13.5 builds different code" (or different register counts, kernel
attributes, constant data, symbols or segments, or a different ELF header
or section). With the same ptxas it says "its code differs from this
server's build" (or its register counts, kernel attributes, constant data,
symbols, segments, ELF header or a named section). Constant data is the
constant banks' bytes and sizes, the parameter bank included. A kernel on one
side only never names a version: "its kernels differ from this server's
build". `detail` names what differs.

Where the answer goes:

* `import.json` keeps the whole result under `verdict`
  (`lineinfo-split/import-check@3`): `state`, `why`, `detail` (ptxas's
  error, or what differs), both ptxas versions, the build used and the rule
  that picked it (`ptxas.used`, `ptxas.rule`: exact, newer patch, newer
  release or newest), for a rebuild with other code the kind that differs
  first and how many instructions (`differs_in`, `instructions`), the
  options of the matching build (else the note's), the number of builds, `ptx_sha256` (the PTX it
  ran on), `cubin_sha256`, `final` and, for a result that is not final,
  `runs`, `differs` and `retry_after`. A result of an older schema is
  checked again once.
* A stored result is reused while it holds. A verified one holds while the
  verdict store still reads the bytes verified, even under another ptxas, so
  the page and the edits agree. An unverified one holds while this server's
  ptxas and the shipped builds (`ptxas.shipped`) are the ones it ran under,
  so a deployment that starts shipping a build checks its imports again. A
  result that a later try could change (a
  timeout, a ptxas killed by a signal, no ptxas, a check that failed or ran
  out of time, a store that would not take the record) has `final: false`
  and holds for 15 minutes (`retry_after`). An apply never waits on its
  rerun: it goes by that answer, and once the 15 minutes have passed it
  starts the rerun in the background, whose answer the next edit reads. A
  re-import runs it again at once. Only a completed compare whose rebuild
  differs in code or register counts under the same ptxas counts as a run
  (`differs`; `runs` counts them), and the second such answer is final. A
  check that could not finish (a timeout, a kill, a failure, a store
  refusal, running out of time, a wait for another check) counts none and
  is never final. A re-import
  of the same cubin whose PTX differs (one that adds PTX, say) is checked on
  the incoming bundle's PTX, which is kept beside the record
  (`<workdir>/<name>/import_check.ptx`) for later reruns until a new cubin
  is imported.
* The `import_binary` reply carries `verdict: {state, why?, label?, tip?,
  next?, ptxas: {cubin, server, used?}}`, where `used` appears when a shipped
  build, not this server's ptxas, rebuilt the PTX, and `label` and `tip` are
  the page's words for an import that does not read verified. When no build
  here is the cubin's own ptxas and the rebuild differs, `next` starts with
  the user step: "This server has no ptxas 12.9.83. To verify it here, build
  it with ptxas 13.5.37, 12.8.93, ... or 13.4.59 and import it again.", and
  for Triton also "For Triton, point TRITON_PTXAS_PATH and TRITON_PTXAS_BLACKWELL_PATH at
  the bin/ptxas of a CUDA toolkit of that version." The rest of `next` says
  what an unverified verdict means for SASS
  edits: "Its SASS edits read unverified, so check one on a GPU against the
  original.", "Its SASS edits read unverified until a later check passes.
  A re-import checks it again at once; an edit starts that check in the
  background once 15 minutes have passed." (for a result that is not final),
  or "Its first SASS edit checks it." (not checked yet). The capture client prints the verdict on its
  "sent ... to ..." line (verified, or unverified and why).
* The page reads `import.verdict`, which the serve overlays on the artifact
  as it does the launches, so the artifact file and its version stay as they
  were. The overlay shows the stored check only when it is of the artifact's
  own `import.cubin_sha256`, so during a re-import a new artifact never shows
  the check of the cubin before it, and an import with no check of its cubin
  reads "not checked yet". A stored verified check whose bytes the verdict
  store no longer reads verified also reads "not checked yet", so the next
  apply checks it again; the overlay's ETag covers that store lookup. An
  unverified import's line in the source pane shows the verdict's `label`
  and why, with `tip` and `next` as its title, and the header badge's title
  says the label and why too. The labels are plain words: "Rebuilds differently" when our ptxas builds other code from the
  PTX, with a tip such as "Our ptxas 13.5.37 builds 115 of 784 instructions
  differently from this PTX."; "No PTX to rebuild"; "Not checked yet"; and "Not
  rebuilt here" for a check that stopped. A page from an older serve says
  `unverified`. A verified import shows nothing there, like a native build.
* An edit of an import reads verified only when that import's own check
  is verified. Its words alone could read verified through another cubin
  with the same words, so the apply decides by the answer of the import's
  check before it writes anything, on the exact bytes it applies to as it
  snapshotted them: when that answer is not verified, nothing the edit
  writes is recorded verified, not even for a moment. Bytes other than the
  import's base (an earlier edit, or a cubin a re-import has since
  replaced) read verified only when the verdict store reads them verified.
  A final
  unverified answer also marks the edit in the verdict store ("unverified
  import"), so every later reader agrees, and its reason reads "its import
  is unverified: <why>". An answer that is not final leaves no mark, and the
  edit says why in a few words: "its import is not checked yet", "its
  import's check could not finish: <why>" or "its import's code differs from
  this build (checking again)". Once a later check verifies the import, the
  same edit made again reads verified. An unverified
  `sass_textedit` of an unverified import adds `verdict.import_why`, the
  import's own reason.
* An import made before the check existed, or whose stored result no longer
  holds, is checked again just before its next `sass_textedit` apply, only
  while the live artifact, the import record and the cubin name the same
  bytes. The check runs without the build lock, since it can take minutes;
  the lock covers only the record write, and an import runs its own check
  after its refusals (a taken name, a subject collision, an arch mismatch,
  an unknown kernel) and before it takes the lock, so a refused import runs
  no ptxas and records nothing. A dump, a `check_only` and a
  `vsass.dry_run` read the stored verdict and write nothing. When the build
  lock is busy, or the result cannot be stored in `import.json`, the edit
  still goes by the answer the check gave; when no answer can be had (the
  record and the cubin disagree, or the check fails), it goes by "not
  checked yet".

### The shipped ptxas builds

A DSL can build with its own ptxas. Triton 3.7 to 3.9 bring NVIDIA's ptxas
(`cmake/nvidia-toolchain-version.json` in each release), and CuTe DSL 4.8 and
4.9 build with the one in their `[cu13]` package, so their imports
differ from this server's own ptxas (13.5.37 by default, `rsi_core/toolkit.py`) in code or kernel attributes, though
nothing is wrong with them. So every deployment ships those exact builds, and
the check (`import_verify.candidates`) rebuilds an
import with the one whose version its note names, else with the nearest newer
patch of that release here, else the next newer release, from the shipped builds
and this server's own, and with none newer the newest here. A build that does not
take the PTX gives way to the next. The compare then lets differ only what
describes the build: the CUDA API version and source language a kernel names, an
unused pre-exit flag (`EIATTR_PREEXIT_USED` 0) and the toolkit note
(`.note.nv.cuinfo`). Every other attribute is compared, so the code, register
counts, constant banks, driver compatibility records (`.nv.compat`), stack and
shared memory sizes, barrier counts, parameter bank, launch bounds and the
code-offset tables the driver patches by must be ptxas's own (`lineinfo_split/import_ptxas.py`).
These builds exist only to check what a DSL's own bundled ptxas made; people compile with CUDA 13.5:

| Version | Used by | ptxas bytes |
|---|---|---|
| 12.8.93 | Triton 3.7, below sm_100 (`ptxas`) | 31,912,192 |
| 12.9.86 | Triton 3.8 and 3.9, below sm_100 (`ptxas`) | 34,931,056 |
| 13.1.80 | Triton 3.7, sm_100 and up (`ptxas-blackwell`) | 41,369,696 |
| 13.3.33 | Triton 3.8, sm_100 and up (`ptxas-blackwell`) | 48,342,408 |
| 13.4.59 | Triton 3.9, sm_100 and up (`ptxas-blackwell`); CuTe DSL 4.8 and 4.9 with `[cu13]` | 51,967,496 |

That is 208,522,848 bytes (198.9 MiB) on each deployment's disk.

With these builds, Triton's own tutorials built by Triton 3.6 to 3.9 for
sm_120a all verified (80 of 80), and so did CUTLASS's CuTe DSL examples built
by the `[cu13]` packages of CuTe DSL 4.8 and 4.9 (10 of 10). CuTe DSL's default
CUDA 12 packages build with ptxas 12.9.83, and its 4.7.1 `[cu13]` package with
13.3.27. NVIDIA's redistributable archive has no cuda_nvcc of either version,
so those imports stay unverified.

* **Source.** Each build is `bin/ptxas` from NVIDIA's own cuda_nvcc
  redistributable archive for linux-x86_64
  (`developer.download.nvidia.com/compute/cuda/redist/`).
  `lineinfo_split/import_ptxas.json` pins the archive's sha256 and size, as
  that version's `redistrib_*.json` lists them, and the binary's own sha256
  and size. To add a version, add its row there, taken from NVIDIA's manifest.
  The repository holds no NVIDIA binary: each deployment downloads the
  archive from NVIDIA itself, under NVIDIA's terms.
* **Shipped, never downloaded at runtime.** A deployment writes the builds
  when it is built or installed, and the serve only reads them:
  * the Modal studio image, at build time, in `/opt/kg/import-ptxas`
    (`studio/cloud/_app_image.py:_import_ptxas_command`);
  * anywhere else, `python -m lineinfo_split.import_ptxas fetch DIR`, which
    `check DIR` verifies.

  Each writer refuses an archive or a binary whose sha256 is not its pin's,
  and each keeps a build that is already in place with its pin.
* **Picked by version.** The check tries a build in the order of step 6
  above, and only while the file is still a regular file with its pinned
  size and sha256. The check hashes the file on an open descriptor and runs
  that descriptor, so a file replaced meanwhile never runs. The check
  guards against a corrupted or replaced build, not against the serve's own
  user, and that user can already rewrite the serve's code, so the hash is
  no sandbox. When the build that rebuilt it is not the cubin's own version
  and its code differs, the verdict reads "Rebuilds differently" with the user
  step in `next`. The step offers only the
  builds whose `--help` allows the import's arch (each pin's `arches`; 12.8.93
  builds no sm_103a, and neither 12.8 nor 12.9 builds sm_110a), and there is
  none when the import holds other kernels than its PTX, which no ptxas fixes.
  A relative `KSCOPE_IMPORT_PTXAS_DIR` ships nothing, and `check` says so.

| var | default | what it does |
|---|---|---|
| `KSCOPE_IMPORT_PTXAS_DIR` | unset (no shipped builds) | the directory of the import check's exact ptxas builds, one `<version>/ptxas` each (`lineinfo_split/import_ptxas.py`) |
| `KSCOPE_IMPORT_RUN` | unset (off) | `1` lets a public serve (`KSCOPE_PUBLIC=1`) run imports, each as our own ptxas build of its PTX and never the uploaded cubin; `0` or unset refuses every import run there, any other value refuses the serve (`serve/server.py:import_run_switch`, §12). Turn it on for a public serve only deliberately |

## 12. Running an import on a public serve

A public serve (`KSCOPE_PUBLIC=1`) runs kernels for visitors it does not
know, so it never hands a cubin someone uploaded to the GPU driver, whose bytes
could be crafted to attack the driver. Such a serve may still run an import,
by running our own ptxas build of the import's PTX in place of the upload.

* **The switch.** `KSCOPE_IMPORT_RUN` (`serve/server.py:import_run_switch`)
  is off by default: unset, empty or `0` is off, `1` is on, and any other
  value refuses the serve at start, naming the variable. It matters only on a
  public serve. A serve that is not public runs imports as §8 says, and the
  switch there needs only a valid value.
* **What an import becomes.** With both switches on
  (`serve/import_ops.py:builds_ours`), an import of a request's bundle
  rebuilds the bundle's PTX with the ptxas that `import_verify.candidates`
  picks (§11, "The shipped ptxas builds": the cubin's own version, else the
  nearest newer patch, else the next newer release, else the newest here). That
  build becomes the import's working cubin, its versions and its artifact, so
  the uploaded bytes are never written under the work or data directory. The
  import record (`import.json`) gets a block `ours` naming our build's
  sha256, the upload's sha256, both ptxas versions with the rule that picked
  ours, whether the code is the same (`same_code`), and how many instructions
  differ of how many (`instructions`, or none when the compare cannot count).
  `import_ops.our_build` reads that block only while it names the record's
  current `cubin_sha256`.
* **The captured launch.** A launch in the bundle that was captured on the
  upload is kept and moved to our build (its `cubin_sha256` becomes ours).
  `import_launches._check_against_artifact` then checks its parameter layout
  and arch against our build, as for any launch, so a launch whose parameters
  do not fit our build is refused there and never replays.
* **When no build of ours exists.** The import is stored as before this
  switch, with the upload as its working cubin and no launch kept, and every
  run, trace, ktime, profile or other load of it is refused before anything
  is loaded (`import_ops.public_run_refusal`, HTTP 403, stage `run`, code
  `import_not_rebuilt`). The error says the kernel is imported, that this
  public server runs only its own ptxas build of an import's PTX, and why in
  one plain line: "no PTX in the file", "PTX newer than our newest ptxas
  accepts", "PTX our ptxas cannot build", "no ptxas on this server builds for
  its GPU", "our ptxas build did not finish, so import it again" (a timeout or a
  busy check), "its import did not finish, so import it again" (an import cut
  off before its record) or "it was imported before this server ran imports, so
  import it again" (our ptxas built it, but no build of ours was kept). With `KSCOPE_IMPORT_RUN` off, every import on a public
  serve is refused the same way, with "this public server does not run
  imports". The starting kernels the release installs are not refused, since
  a public serve has always run the release's own bundles: an import whose
  working cubin is byte for byte one a starting kernel ships
  (`starting_kernels.shipped_cubins`, by sha256) runs as it is.
* **Bytes, not only the record.** The run gate checks the record first, and
  then the sha256 of the base cubin it judged, whose read refuses any other
  bytes, so the base a run builds on is our build or a starting kernel's
  whatever the record says. A recorded SASS edit on that base is read against
  its own record and judged by the verification gate, as any edit is. An import
  puts its cubin in place before it writes its record, so on a public serve it
  first adds the incoming cubin's sha256 to the set in `import.pending.json`
  beside the record (only when no build of ours replaces the upload), which a hosted restart keeps (`studio/cloud/persist.py`): a run of
  those bytes, or a restart, before the record names them refuses, with "its
  import did not finish, so import it again". The set names only bytes an
  import put, or was about to put, in place with no record yet, so it refuses
  no other bytes (a native build that reproduces such an upload byte for byte
  is refused too, which only a re-import or a new build clears). A record that
  names the cubin in place clears the set. A failed import takes its own sha256
  out unless its cubin is in place and the record does not already name it,
  and leaves what earlier cut-off imports added. A record that is gone but whose
  durable index row says import (`launch.records.is_imported`) leaves the
  judged bytes to decide. A saved state of an import
  (`serve/patches.py:public_import_state_refusal`) runs only when its own
  cubin is the import's current build of ours or a starting kernel's, or it is
  an edit of a starting kernel, which the verification gate judges. Our build
  runs only while `KSCOPE_IMPORT_RUN` is on: switched off, a build of ours
  made earlier refuses like any other import, and the page shows no
  `import.ours` for it.
* **What the page shows.** The serve overlays `import.ours` on the artifact
  (`import_launches.overlay_launches`: `ptxas`, `cubin_ptxas`,
  `same_code`, `differ`, `of`) while our build holds. When the code
  differs, the import's line in the source pane shows the badge "Runs as our ptxas
  12.9.86 build" (the real version), and its title, which the header badge's
  title repeats, says "Our ptxas 12.9.86 builds 115 of 784 instructions
  differently from this PTX, which was built with ptxas 12.9.83. Runs here use
  our build." When every instruction matches, as when only the register count
  differs, or without a count, it says "builds this PTX differently",
  and without the upload's version it leaves out the "which was built" part.
  When the code is the same, the page shows nothing extra, as for a native
  build. On a public serve (`/api/status` `public`, which the page reads
  through `UICaps.status()`), an import without `ours` whose verdict is "No
  PTX to rebuild" shows the badge "No PTX, so it cannot run here." in its
  place (`webui/importview.js`).
