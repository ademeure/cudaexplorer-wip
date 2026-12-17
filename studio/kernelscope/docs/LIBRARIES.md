# Header libraries a kernel may include

A kernel can use NVIDIA's header libraries. This page says where each comes from, how a build finds
one, and how a deployment ships one.

## Where a library comes from

- **The toolkit's own libraries** need nothing. CUB, Thrust, libcudacxx (`cuda/std`) and cooperative
  groups ship under the toolkit's include directory, and every build finds them.
- **A library outside the toolkit** is pinned in `src/lineinfo_split/libraries.json`: its name, its
  commit, the sha256 of its extracted tree, its include directories and its licence. Today that is
  CUTLASS 4.2.1 with CuTe (`cutlass`, BSD-3-Clause).
- **A person's own headers** go in their posted tree, as before.

A kernel uses a shipped library by including its headers (`#include <cutlass/gemm/device/gemm.h>`).
Every compile and parse of posted source searches each shipped tree's include directories after the
build's own (`libraries.system_flags`, as `-isystem`). A request names no library, path or URL, and
nothing is downloaded when a request arrives.

A posted header wins over a shipped library's header of the same name. Between a shipped library and
the toolkit the two compilers differ: nvcc searches the shipped library before its own CCCL
directory, and the libclang parse searches CCCL first. CUTLASS ships `cutlass/`, `cute/` and the
three headers its own examples share (`helper.h`, `gather_tensor.hpp` and `dist_gemm_helpers.h`,
from `examples/common`, so that an example pasted from its repository builds as it is). The toolkit
ships none of those names, so nothing collides today. A pin whose include directories hold a name the toolkit also ships (a newer
CCCL, say) must not be added until both search the same order.

The build memo and the dependency scan's record name each shipped library and its pin's id
(`libraries.identity`, `libraries.pin_id`: a hash of the pin's tree hash and of the members it
keeps), so a build made under one pin is never answered from another's, whether the other is
another commit or other members of the same one.

## Going to a library name's definition

With the Settings dialog's "Go to definitions in library headers" on (`src.libraryDefinitions`, off by
default, and it needs "Library headers" on), F12, Ctrl+click and Peek on a name the person's own files
do not declare open its declaration, read-only, in a header the kernel's build on screen read: CUB,
Thrust and libcudacxx (the `cccl` root), a shipped library such as CUTLASS, or the toolkit's own
headers. The host's headers (libstdc++, the C library) are never searched. An `#include <...>` line
naming such a header opens it. The person's own files always answer first.

The serve keeps the list of the headers read by the build that made the kernel's version on screen,
by label, root and sha256 (`library_sources.record_deps`). Every build that persists writes it, also one that lands on an existing version, and so does a
checkout's or an exact undo's replay of an earlier version, which puts that version's own build's list
back. A build with library headers or the memo off clears it, and so does a replay of a version built
before builds kept a list; it is then unknown until the next build. A SASS patch builds nothing and
keeps it. The list lives in a hidden folder of the kernel's work directory (`.library_deps/`, about
25 KB gzip for a CUB kernel), so it is the serve's own state: no export, share or import carries it,
nor a hosted studio's save. So after a hosted studio restarts, a library answer for a kernel waits for that
kernel's next build, and a build the memo answers counts.
`library_symbol` names the headers of that list that declare the name, best first, with the headers
that declare the optional `class` first (`library_names.py`), and the page reads them with
`library_source` and finds the line with its own scan (`webui/srcide.js`). An ask reads each listed
header (about 500 for a CUB kernel) to check its hash and scans only those whose text holds the name;
a scanned header is kept in the serve process by its hash, so it is never scanned again. Both ops run
in the serve, never on the kernel's lane, so an ask never waits for a build of the kernel or holds one
up. A header under a root a reader may not see, the toolkit's own for anyone but the studio's owner, is
never named or shown: the page says "Defined in a library header that cannot be shown here." with the
reason.

## How a deployment ships one

`python -m lineinfo_split.libraries fetch DEST` is the one writer, run when a deployment is built or
installed. For each pin it keeps a tree already in `DEST/<name>/<pin id>/` that still has the
pinned hash. The directory is named by the pin's id, so two pins never share one: two pins of one
commit that keep different members lie side by side, and a release being prepared never changes
the tree a running serve reads. Trees of earlier pins stay where they are (27 MB for CUTLASS) and
are never searched. Otherwise it extracts the pin's include directories and licence file from the commit's source
archive into a temporary directory, hashes the tree, and renames it into place only when the hash is
the pin's. The tree is left read-only. Under a pinned include directory, an archive member that is
a link, or anything else but a plain file or directory, refuses the fetch. So does a file or a
byte more than the pin counts, before it is written. The rest of the archive is not read. A tree is
checked once more where it lies after the rename, so a file swapped while it was laid down is
found. `--archives DIR` reads `<name>-<commit>.tar.gz` from that directory when the file is there,
and downloads otherwise.
`--limit S` ends a fetch that takes longer, through its own cleanup. With `--warn`, for a
release's step, any failure is one `WARNING libraries:` line and exit 0. `check [DEST]` exits 1 unless every pinned tree is in place and intact.

The pin covers the tree and not the archive's bytes, because a forge may pack one commit two ways.
The hash is over each regular file's path, size and content. Mode bits and empty directories are not
in it. A shipped tree holds its pinned files and nothing else: a link, or any entry the pin does not
cover, makes it not the pinned tree.

A process searches the libraries that were intact when it first looked, and keeps that first look
for its life: the tool sandbox's read roots and its caches were fixed against it. So a library laid
down while a process runs is never searched by half of it. A serve's op workers are processes of
their own, started as they are needed, so after a fetch under a running serve a new worker
searches the library while older ones do not. Each is consistent with itself, and the caches on
disk are keyed by the identity above, so no answer is wrong, but the library is fully there only
after the serve's restart, which every release brings. A fetch therefore runs before the serve
starts. A first look that could not read a tree (too many open files, say) is not kept, and the
next call looks again.

A compile searches a library's include directories only while its tree is intact. The tree is hashed
once, and again whenever the path, kind, inode, size, mtime or ctime of any entry under it changes.
A walk of the tree reads that state (3 ms for CUTLASS's 875 files), at most once a second. The tree
must also be where its name says: a link in `DEST/<name>` or `DEST/<name>/<pin id>` ships nothing.
The tool sandbox may read each intact tree, and never the directory above it. A person's serve is
confined to its read roots before its tool sandbox starts, so those roots hold each intact tree too
(`serve/personal_backend.py:public_reads`).

CUDA Explorer's own deployments do not run the fetch for you, so a studio searches no library
outside the toolkit until you lay one down and name its directory. Run
`python -m lineinfo_split.libraries fetch DEST` once, set `KSCOPE_LIBRARY_DIR=DEST` in the serve's
environment, and start (or restart) the serve. `check DEST` tells you whether the trees are intact.

A deployment script that runs the fetch on every release should use `fetch --warn`, so that a fetch
that fails never stops a release or a start: its stdout is one line, what it laid down or a
`WARNING libraries:` line, and its exit is 0. The serve then runs without that library, and a kernel
that includes it fails to compile with the compiler's own "No such file" until a later fetch
succeeds. Run the fetch from the release's own code, so that it uses that release's pin file.

To pin a new commit, export it, run `python -m lineinfo_split.libraries digest TREE include ...` and
write the three numbers it prints into the pin.

| var | default | what it does |
|---|---|---|
| `KSCOPE_LIBRARY_DIR` | unset (no library outside the toolkit) | the directory of the pinned header libraries, one `<name>/<pin id>/` tree each (`lineinfo_split/libraries.py`) |
| `KSCOPE_LIBRARY_PINS` | unset (the shipped `libraries.json`) | another pin file, by absolute path, for a deployment that ships other libraries and for the tests' fixture library (`lineinfo_split/libraries.py`) |
