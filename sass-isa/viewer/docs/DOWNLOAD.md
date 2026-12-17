# Offline download of the viewer

A download is the ISA viewer for one architecture as a single `.tar.gz` that runs on a person's own Linux or
macOS computer with no internet. It is the real server (`serve.py`, stdlib Python 3) and the real page, so it
adds no second viewer. `scripts/viewer_download.py` at the repo root cuts one.

## What is in one

| part | where in the download | from |
|---|---|---|
| the page and the server | `sass-isa/viewer/` | this checkout, without tests and docs |
| the Python tools the server imports, and `rsi_core` | `sass-isa/tools/` | this checkout |
| the schema, its sidecars and its witness file | `sass-isa/schemas/<arch>/` | the `<arch>/` folder of a schema tree (`--schemas`, by default this checkout's `sass-isa/schemas/`) |
| `sass` and `seed-gen`, plus `corpus-index` with a corpus | `bin/` | built for the download's platform |
| the store's native library, `libviewerstore` (`.so`, or `.dylib` on macOS) | `sass-isa/native/viewerstore/`, as `target/release/<lib>` beside the crate's `src/` and `REF_SHA`. `sass-isa/tools/viewerstore.py` loads it and checks its `lib.rs` against `src/lib.rs` and its port stamp against the stamp it computes from the shipped Python; only a cut for another platform reads `REF_SHA` | built for the download's platform (step 1 of "Cut one" names the build for each) and put in `--bin-dir`; a cut without it refuses, a cut for the machine's own platform loads it through the download's own loader and refuses a stale or invalid one, a cut for another platform refuses what it can see without loading it (below), and the smoke loads it the same way, on the target platform the full check |
| one Corpus Search member (optional) | `corpus/<arch>/` | `viewer_download.py member` |
| the Timing law | `sass-isa/timing/` | this checkout |
| the licences of CUDA Explorer's code and data, the notices of the third-party code in it and in `bin/`, and the notices of the corpus content it ships | `LICENSE`, `sass-isa/LICENSE`, `THIRD_PARTY_NOTICES.md` and `licenses/`; `NOTICES.md`, which names each corpus source with its upstream and licence; and `THIRD_PARTY_LICENSES.md`, only when the corpus holds `curated_selfcontained` | this checkout; the tool, from the member's `selected_sources` and the source catalog that `--catalog` names; the `THIRD_PARTY_LICENSES.md` beside that catalog folder, the licence texts of the projects `curated_selfcontained` quotes |
| the launcher, the provenance, every file's sha256 and every link | `start`, `README.txt`, `MANIFEST.sha256`, `LINKS.txt` | the tool |

A cut for another platform cannot load `libviewerstore`, so it checks what it can read. The library must be a
whole library of that platform's kind and CPU: an x86-64 ELF shared object whose program headers lie inside the
file, or an arm64 Mach-O dylib whose load commands lie inside it, alone or as the arm64 slice of a whole universal
file. The port stamp that the download's own Python gives (`viewerstore.LIB.ref_sha()`, run once on the staged
tree) must equal the staged `REF_SHA`, and each image must hold that stamp and the exact bytes of the staged
`lib.rs`, because the library embeds both. These are byte searches, not the loader's checks, so two stale libraries
still pass: one with the expected stamp and `lib.rs` appended to it, and one built from an older `lib.rs` that
contains the current one whole, which happens when lines were since removed only from its start or end. The smoke on the target
platform stays the full check.

`./start [PORT]` picks a free port on 127.0.0.1 when none is given, prints the URL, and runs the server
under `env -i` with only the settings it needs. Caches and the server's home stay in `./state`, so deleting
the folder removes everything. The download contacts no other host, and it holds no NVIDIA binary and no
CUDA toolkit header text.

Without nvdisasm, four features refuse by name: the nvdisasm compare beside a decode, cubin upload, the
Atlas's "ask nvdisasm", and the encodings column of a corpus kernel, because the corpus stores no encodings. Assemble runs with
`SASS_ASSEMBLE_ORACLE_VERIFY=0`, so its bytes are checked against our own decode only. `/api/assemble`
then answers `oracle_checked: false`, and the Atlas says the bytes were not read back
through nvdisasm. The SASS Checker panel works as it does when served, because it checks each line with our own
assembler only.

## Cut one

Run these from the repo root, on a Linux host for a Linux download.

1. Put `sass`, `seed-gen`, `corpus-index` and `libviewerstore` for the target platform in one folder.
   - Linux: build `sass`, `seed-gen` and `corpus-index` static (`-p regen-seedgen --bin seed-gen` and
     `-p corpus-index --bin corpus-index`, `--target x86_64-unknown-linux-musl`, with zig as the C compiler
     as `scripts/regen_build_static.sh` does), so they need no particular glibc. Remap the source
     and cargo-registry paths (`--remap-path-prefix`) so no build-host path ends up in the binaries.
     `libviewerstore.so` cannot be static, because Python loads it. `make viewerstore-native` gives a library
     that binds symbol versions of the build host's glibc, so build it on the oldest glibc the download should
     run on (a manylinux_2_28 container, for example, with the paths remapped). The cut reads the need from the
     library and the README states it.
   - macOS: a native build, in two cargo calls because `--bin` filters every `-p`:
     `cargo build --locked --profile fast -p regen-bin --bin sass`, then
     `cargo build --locked --profile fast -p corpus-index -p regen-seedgen`, and `make viewerstore-native`
     for `libviewerstore.dylib`.
2. Only for a corpus version, make a download-ready member once per arch and parts from an index built with
   `--redistributable` and without `--keep-arr` (`redistributable_filter: true` in `meta.json`, and no
   `redistributable_keep_arr: true`, because `--keep-arr` keeps all-rights-reserved sources). Both `member`
   and `cut` refuse any other index:

   ```sh
   python3 scripts/viewer_download.py member --source <packed member> --parts <all or source> \
     --source-root <corpus sources folder> --corpus-index-bin <a corpus-index that runs here> --out <dir>
   ```

   `search.v3` and `kernels.jsonl` stay byte-identical. `aux.v1` is repacked with only the asked parts:
   `all` keeps PTX, the PTX line map, source text and the source-to-SASS map, and `source` keeps the last
   two. A source file's text is kept only when it sits under a `--source-root`, its path is not a CUDA
   toolkit header's (a toolkit include tree, `site-packages/nvidia/`, `/usr/include/`), and its name is not
   one of the toolkit's own header names (read from `--toolkit-include`, without CCCL). The paths in the
   source-to-SASS map stay, so a row still says `mma.hpp:1073`, but that file's text is gone. `meta.json`
   stays byte-identical too, with the build host's paths (the viewer's witness binding hashes its corpus
   path), which is one reason a corpus download is not for publication. The member's `download-member.json` binds the sha256 of its four files,
   and `cut` refuses a member whose files differ or that this step did not make. `dropped-source-files.txt`
   lists every file whose text went. It needs the `zstd` command.
3. Cut:

   ```sh
   python3 scripts/viewer_download.py cut --arch sm_103a --platform <linux-x86_64 or macos-arm64> \
     --bin-dir <dir> [--schemas <schema tree>] \
     [--corpus <member dir> --catalog <source catalog> --not-for-publication] --out <dir>
   ```

   A download without a corpus carries the licences and notices of everything in it. A corpus lacks its
   sources' licence texts and names the build host's folders, so a cut with `--corpus` refuses unless
   `--not-for-publication` is given, and then its `README.txt` opens with a NOT FOR PUBLICATION line. It
   writes `<out>/<name>/` and `<out>/<name>.tar.gz`, named
   `cuda-explorer-viewer-<arch>-<platform>[-corpus]-<date>` unless `--name` says otherwise. With a corpus,
   `--catalog` names the source catalog: a folder of `*.toml` files of `[[source]]` tables (`name`, `kind`, the
   upstream fields of that kind, `license`, and `redistributable = { sass = ..., source = ... }`), with
   `retired/*.toml` holding `[[renamed]]` and `[[removed]]` tables for names older indexes still select. The cut
   names each of the member's `selected_sources` in `NOTICES.md` with the upstream and licence that catalog
   states (a renamed source by its successor's entry), and it
   refuses, by the source's name, a source the catalog does not know, gives no licence, or does not mark
   redistributable for both its SASS and its source. It checks the member before it stages anything, so a
   refused member leaves no folder behind.
4. Prove it: `python3 scripts/viewer_download.py smoke <archive>` unpacks it into an empty folder, checks
   `MANIFEST.sha256` (and that no file is unlisted) and `LINKS.txt`, and reports under `publishable` why the
   download may not be published: a corpus, a missing licence or notice file, and a corpus `meta.json` that is
   not a redistributable build without `--keep-arr`. That
   report does not fail the smoke. It then starts `./start` with only
   `PATH=/usr/bin:/bin`, waits for the corpus to warm, and probes the pages, the schema, decode, assemble,
   the SASS Checker panel, ISA search, explain, the atlas, the Timing law, form search, the builder, the
   nvdisasm refusals of the compare and of the builder's "ask nvdisasm" and, with a corpus, Corpus Search and
   a corpus kernel with the PTX and source its version promises. To show it contacts no other host, run it inside a
   sandbox with only loopback, for example
   `bwrap --unshare-net --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp -- env -i PATH=/usr/bin:/bin python3 scripts/viewer_download.py smoke <archive>`.

## Run one

```sh
tar -xzf cuda-explorer-viewer-sm_103a-macos-arm64-20261217.tar.gz
cd cuda-explorer-viewer-sm_103a-macos-arm64-20261217
./start          # prints http://127.0.0.1:<port>/ ; Ctrl-C stops it
```

It needs Python 3.11 or newer, and on Linux the glibc that its README names. `./start` takes the newest
`python3.x` on `PATH`, then Homebrew's, and says so plainly when there is none. macOS's own `/usr/bin/python3` is 3.9, so install one with
`brew install python@3.12`. Temp files go to the person's own `TMPDIR` (else `/tmp`), which on macOS is short
enough for the corpus helper's Unix socket, whose path may be at most 104 bytes; with a longer one, Corpus
Search still works, only slower to start.

## Sizes (sm_103a, 2026-11-13)

Measured on cut 7, the files `viewer_download.py cut` wrote at 01:29Z and 01:39Z on 2026-11-13, with the SASS
lines panel, and the corpus versions cut from the CUDA 13.5 compact corpus of sm_103a (9,435 kernels, PTX for
6,646, source for 2,043; the index built at 23:28Z on 2026-11-12).

| version | Linux download | macOS download |
|---|---:|---:|
| no corpus | 18.0 MB | 17.4 MB |
| corpus with source, no PTX | 68.9 MB | 68.0 MB |
| corpus with PTX and source | 127.2 MB | 126.2 MB |

The corpus search core is `search.v3` (26.6 MB, already compressed) and `kernels.jsonl` (3.8 MB, 0.4 MB
gzipped). The full `aux.v1` is 81.2 MB, most of it PTX, and the source-only one is 22.7 MB.
