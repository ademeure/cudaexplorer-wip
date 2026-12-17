# ISA Viewer

The ISA Viewer is the web app over CUDA Explorer's instruction tables. One process browses,
decodes, assembles, explains and searches the SASS of every architecture the repository ships
schemas for: `sm_75`, `sm_80`, `sm_89`, `sm_90a`, `sm_100a`, `sm_103a` and `sm_120a`. The server
is standard-library Python (`serve.py`, then `server/`), and the page is plain JavaScript
(`app.js` and `app/*.js`, the atlas `atlas.js` and `atlas/*.js`), with no build step.

To use it, see [docs/local.md](../../docs/local.md) ("Browse the ISA without CUDA"). This README is
for people who change or host the viewer.

## One viewer, scoped to the selected architecture

The header's architecture picker decides what every view shows: Browse, the bit map, Decode, the
SASS Checker, ISA search, the evidence, PTX ↔ SASS, cuTile, corpus expansion and random real
samples. Every stateful request and every share link carries the selected architecture, and the
per-arch schemas, sidecar files, caches and witness sets are never reused across architectures.
A view the selected architecture cannot serve is disabled, rather than filled from another one.

Corpus Search also searches the selected architecture by default. Its **All SMs** scope is the one
exception: an unscoped query runs over every corpus member at once and returns a tally per
architecture.

`GET /api/archs` is the page's manifest of what each architecture can do. A capability is on only
while the file behind it is present and bound, by sha256, to the schema the server decodes with,
and otherwise `/api/archs` names the reason it is off. [docs/EVIDENCE.md](docs/EVIDENCE.md)
explains the rules.

## Pages

| Page | What it is |
|---|---|
| `index.html` | The main viewer: Browse, Decode, the Instruction Atlas and its Encoding Lab, the SASS Checker, Corpus Search, PTX ↔ SASS, cuTile, Compare ISA Versions and the timing law |
| `atlas.html` | The atlas alone: one mnemonic's modifiers, PTX, operands, registers and bits. `?embed=1&host=<origin>` is the compact page KernelScope frames (`atlas_embed.js`) |
| `arch_diff.html` | Compare ISA Versions: an A→B schema comparison, framed by the main viewer or opened alone |
| `value_waveform.html` | A waveform of where an edited kernel's output buffer departs from a baseline (`POST /api/value_diff`) |

Every page reads its data from `serve.py`'s `/api/...` routes, so a plain static server shows the
pages but no data. The one exception is a page baked by `tools/export_static_viewer.py` (below).
[docs/PAGES.md](docs/PAGES.md) describes each page and view, and
[docs/FRONTEND.md](docs/FRONTEND.md) the page code.

## Running it

`uv run local.py --viewer` from the repository root starts the viewer at
`http://127.0.0.1:8765/` with `--reference-only`: it runs no NVIDIA tool, so Decode of a new word,
the Encoding Lab and nvdisasm checks are off, and everything else works on any computer.
`uv run local.py --viewer --sass sass-isa/regen-rs/target/release/sass` adds decode and the SASS
Checker through the local assembler (`make sass-native` builds it). Both use the bundled search
examples in `gallery/` as their corpus.

The full viewer runs on Linux with CUDA 13.5's `nvdisasm` on `PATH` (or named by `NVDISASM`) and the
assembler built:

```sh
make sass-native viewerstore-native
uv run --script sass-isa/viewer/serve.py --port 8765 --corpus auto
```

Settings are environment names, such as `VIEWER_PORT`, `CORPUS_INDEXES` or `VIEWER_MEMORY_MAX`,
and a few command-line flags. `serve.py --check-config` prints what it would run with.
[docs/SERVER.md](docs/SERVER.md) lists every setting and describes the routes, the boot, the caches,
memory and the corpus.

The viewer binds `127.0.0.1` unless told otherwise. A viewer that other people reach should run as
a shared one (`VIEWER_SHARED=1`, which runs no NVIDIA tool and keeps no request) or a public one
(`VIEWER_PUBLIC=1`), under a memory ceiling (`VIEWER_MEMORY_MAX`), as SERVER.md explains.

## Corpus Search

Corpus Search reads a packed corpus index: the bundled `gallery/` by default, or the members that
`CORPUS_INDEX` or `CORPUS_INDEXES` name, or those that `--corpus auto` finds under
`VIEWER_DATA_ROOTS`. Without one, only the Search view is greyed out.
[docs/corpus.md](../../docs/corpus.md) describes the bundled corpus, and SERVER.md ("Corpus") the
index format and federation.

A shared viewer runs no nvdisasm, so it cannot list a kernel's branch labels itself. Build them once,
on a host that runs nvdisasm, into each member's label store, and the shared viewer reads them:

```sh
NVDISASM_CACHE=0 uv run --script sass-isa/viewer/serve.py --build-labels --out-dir /tmp/labels
```

SERVER.md ("Kernel label store") has the options and how to install the files.

## Maintainer tools

These scripts check, package or measure a viewer. Each prints its options with `--help`.

| Command | What it does |
|---|---|
| `python3 sass-isa/tools/verify_viewer_arches.py --url URL` | Checks that a running viewer really serves each architecture it lists: the schema it loaded, decode of real corpus words and an arch-scoped corpus search. Exit 0 only when every one is complete |
| `python3 sass-isa/tools/audit_witness_endpoint.py --base-url URL` | Sends every variant of each schema to `/api/witness` and requires the witness to decode back to the same variant |
| `python3 sass-isa/tools/export_static_viewer.py --url URL --primary ARCH --out PAGE.html` | Bakes a running viewer into one self-contained HTML file that works offline: browse, variant detail, the encoding view, search and the atlas. It needs `node` on `PATH` |
| `python3 viewer/tools/memory_steps.py ARCH`, `python3 viewer/tools/lab_memory.py ARCH burst` | Measure the per-byte memory estimates in `server/memory.py` after a schema or code change. Linux only; run them from `sass-isa/` with the `PYTHONPATH` their docstrings give |

SERVER.md ("Checking a running viewer" and "Memory") says what each check proves.

## Testing a change

- `uv run tests/unit.py` runs the quick CPU suite, and `uv run tests/extra.py` the rest.
- With `uv run local.py --viewer` running, `uv run tests/viewer.py` drives the real page in Chromium
  ([docs/local.md](../../docs/local.md) says how to install it). Add `--assembly` when the viewer
  was started with `--sass`.
- Run a scratch viewer on a free port for your own checks (`uv run local.py --viewer --viewer-port
  8865`), and keep it on `127.0.0.1`.

## Reference

| Doc | Covers |
|---|---|
| [docs/SERVER.md](docs/SERVER.md) | Modules, every setting, requests and security headers, boot, caches, memory, corpus backends, kernel disassembly, kernel labels, discovery, checking a running viewer |
| [docs/PAGES.md](docs/PAGES.md) | Each page and view, its address and the contracts it keeps |
| [docs/FRONTEND.md](docs/FRONTEND.md) | The page's modules, boot, navigation, the bit editor, tooltips and testing |
| [docs/EVIDENCE.md](docs/EVIDENCE.md) | The evidence axes, `/api/archs`, per-arch files and their binding rules |
| [../docs/GETTING_STARTED.md](../docs/GETTING_STARTED.md) | SASS, the anatomy of `schema.json`, and the decoder, assembler, round trip and scheduler that use it |
| [../docs/ISA_ATLAS.md](../docs/ISA_ATLAS.md) | The Instruction Atlas and the Encoding Lab |
| [../docs/TIMING_LAW_PAGE.md](../docs/TIMING_LAW_PAGE.md) | The timing law view |
