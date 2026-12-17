# Corpus Search

Corpus Search finds the SASS that real CUDA and PTX code compiled to, and shows you the
source line behind each instruction. It searches 33,751 compiled kernels that come with the
repository, on your CPU, so it works on a Mac with no GPU, CUDA toolkit or account.

## Search from the terminal

Run these from the repository root with [uv](https://docs.astral.sh/uv/). The first run
downloads Python and two small packages, and after that `uv run --offline` works too.

```sh
uv run sass-isa/search.py FFMA --arch sm_89 --family demos
uv run sass-isa/search.py FFMA --arch sm_89 --family demos --show
```

The first finds 27 `FFMA` instructions in three kernels. The second prints the first of
them, `sgemm_tiled`, with its CUDA, PTX and SASS. At offset `0x03e0` you can see that
`FFMA R12, R28, R12, R9` came from PTX line 105 and
[CUDA line 18](../studio/kernelscope/demos/starting/gemm/gemm.cu#L18).

A few more to try:

```sh
uv run sass-isa/search.py 'LDG|STG' --arch sm_89 --limit 3
uv run sass-isa/search.py FFMA --then FFMA --stall-min 1 --arch sm_89
uv run sass-isa/search.py --kernel 26 --json
```

Patterns are regular expressions, so quote them, and they're case sensitive unless you add
`-i`. `--then` matches the very next instruction, and `--stall-min` filters on the stall
count encoded in the first one, which is not a measured time. `--kernel` opens a result by
its ID, which can change between releases. `--help` lists the rest.

## Search in the browser

Corpus Search is part of the ISA Viewer, which a full Modal deployment includes. To run it
on your own computer, start `uv run local.py --viewer` and open
[the multiply-add search](http://127.0.0.1:8765/#arch:sm_89/view:search/q:FFMA/qd:demos).
To use it offline later, run `uv run local.py --viewer --prepare` once while you're online.

On any deployment, select **SM 89**, open **Corpus Search** and choose **Trace a
multiply-add**. Expand `sgemm_tiled`, turn on **PTX** and click the highlighted `FFMA` at
`0x03e0` to bring its CUDA and PTX lines into view. **New search** takes you back to the
suggestions, where **Read a schedule** finds each multiply-add followed straight away by
another. **Filters & display** has the stall and directory filters. Switch the scope to
**All SMs** to search every architecture, though the directory and file filters need
**Selected SM**.

## What you're searching

| Collection | Compiled kernels | Good for |
| --- | ---: | --- |
| `demos` | 35 | Following CUDA lines through PTX to SASS in small examples |
| `ptx` | 27,764 | Comparing instructions, operand types and layouts in focused PTX tests |
| `registry` | 5,952 | CUDA implementations of the project's TorchGraph reference kernels |

Most kernels are compiled for all of `sm_75`, `sm_80`, `sm_89`, `sm_90a`, `sm_100a`,
`sm_103a` and `sm_120a`, or for those that support them, and count once for each. All have PTX, but only 5,987 have CUDA source. Some
kernels, nearly all in `ptx`, compile to the same code as another, so a broad search can
show identical code more than once.

The **Instruction Atlas** and **PTX ↔ SASS** tables in the viewer count instructions from a
separate, much larger study of compiler output, so their numbers won't match your searches.

## Search your own cubins

`sass-isa/tools/build_corpus_index.py` builds a search index from any folder of cubins, so
Corpus Search can cover your own compiles. It needs `nvdisasm` from CUDA 13.5, and Linux or
macOS. A large index is fastest when it is packed for the native helper, which you build once:

```sh
make corpus-index
uv run sass-isa/tools/build_corpus_index.py --corpus ~/my-cubins --out ~/my-index --pack
CORPUS_INDEX=~/my-index uv run sass-isa/viewer/serve.py --corpus explicit
```

The builder disassembles every cubin under `--corpus`, splits it into kernels and writes the
index to `--out`. `--arch sm_100a` limits it to one architecture, `--src` adds CUDA source
lines for cubins built with `-lineinfo`, and `--help` lists the rest. Without `--pack` the
viewer searches the plain index with ripgrep, which is fine for a few thousand kernels.

The viewer can also keep a few certified example encodings per variant from your index, which
the bit editor and the Encoding lab use. Build them with
`uv run sass-isa/viewer/serve.py --build-witnesses` while `CORPUS_INDEX` points at the index.

## Troubleshooting

If a filter leaves you with no matches, choose **Clear filters**. If a complicated regular
expression times out, narrow it or start from a plain mnemonic. If the viewer reports
missing or mismatched examples, restore all six files in `sass-isa/viewer/gallery/` from
the same revision, then check the counts with `uv run sass-isa/search.py --stats`.
