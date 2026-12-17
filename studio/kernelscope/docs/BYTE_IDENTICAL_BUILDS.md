# Why a target and its agent copy do not build to the same bytes

The same source, flags and toolchain, built for a person's target `<name>` and for an agent's copy
`<name>--agent-<id>`, give different cubin bytes. That is why a state checked out across targets (a text
edit, a reschedule or a CompileIQ winner made on a copy) comes back as its source and not as the copy's
SASS patch (`serve/checkout_ops.py`, the `cross` branch, and [EXPERIMENT_TREE.md](EXPERIMENT_TREE.md)).
This page records what makes the bytes differ and what the proof link does about it. Paths are under
`studio/kernelscope/src/lineinfo_split/`.

## What embeds a path

A small test kernel with an anonymous-namespace helper, built with `-O3 -lineinfo -cubin`, showed this
(the measurement was made with an earlier CUDA 13 release, and the mechanism has not changed since):

| Case | Result |
|---|---|
| the same file in two folders with the same basename | the cubins differ |
| a copy in another folder with another basename, as agent copies are made | the cubins differ |
| the same absolute path from another working folder, or the same build twice | identical |
| the same file reached through a symlink whose target differs | differ by 16 bytes |
| a kernel with no internal-linkage names, through a shared symlink | identical |
| no `-lineinfo`, but a `__noinline__` anonymous-namespace function | differ by 16 bytes (`.strtab`) |

Two inputs carry a path into the cubin:

- **The line table** names the source path as given (cicc makes it absolute). It changes `.debug_line`,
  `.debug_str`, `.nv_debug_ptx_txt` and `.rela.debug_line`, and their `.nv.merc.*` twins. The code
  sections (`.text.*`, `.nv.info.*`, `.nv.capmerc.*`) are byte-equal, and so is `cuobjdump -sass`.
- **nvcc's module id** (`_INTERNAL_<hex8>_<len>_<basename>_...`) hashes the file's resolved path and its
  basename. The file's bytes and mtime did not change it in the measurement. So once a translation unit
  has an internal-linkage name, neither a symlink nor a rewrite of the PTX `.file` lines can make two
  folders build the same bytes. Only a real path that is the same for both builds does.

## The proof link's stable name

Both sides of an identity proof compile through one per-build symlink, the proof link, so the original
and the split tree see byte-identical argv (`proof_link.py`). `mint_proof_link` first tries a stable name,
`proofroot-<first 8 hex of sha256(realpath of the kernel folder)>`, and falls back to a unique name when
another live build holds it. The split cubin a target publishes as `<name>.cubin`
is compiled through that link, so it embeds the stable path, and rebuilding a target from the same folder
gives the same bytes. A side link, such as the compile-error probe's, passes `unique_only=True`, so it
never takes the stable name from the build that owns it. The link itself is removed when the build ends,
so the path a published cubin names no longer exists on disk.

A copy lives in another folder under another basename, so its stable name and its module ids differ
from the target's, and the bytes differ with them. Making them equal would need every compile of a
family to see one canonical real path, for example through a private bind mount per build, and the copy's
main file to carry the target's basename. That is not built.

## What reads the embedded path

Only two things read it:

- `pipeline.py:_sass_source_paths` reads the line table's `//## File` lines, and
  `project_path_index` and `project_file_label` then decide whether each is a project file or a library
  file. A build root the project roots do not cover would turn every project row into a library row.
- `_collect_library_files` reads system headers by their full paths.

Everything else joins on basename and line (the `nvtools.py` disassembly, `ktime/where.py`, `crossval.py`
and `inline_sass/matcher.py`) or on address and encoding (`serve/ncu_source.py`, and ktime's and the
traces' `sass_identity`). KernelBox runs, ktime and NCU take cubin bytes and never read the path.
