# Searching every schema-legal form

ISA Search in the viewer finds opcodes, modifiers and variants by name. Below its results, the
**search all schema-legal forms** button goes further: it runs your regular expression over every
form the schema allows for the selected architecture, including forms no compiler has emitted.
`bf16.*e2m1` on `sm_120a`, for example, finds every F2FP form with those two modifiers in that
order. Tick **any order** to match each word separately.

Each form carries a badge that says how much to trust it:

| Badge | Meaning |
| --- | --- |
| `corpus N` | The instruction head was seen N times in the historical sample of compiled kernels. |
| `oracle-verified` | Absent from the sample, but nvdisasm decodes the word to the same text. |
| `hypothesis` | The schema allows it, but nothing has confirmed it yet. |
| `DEFECT` | nvdisasm refuses the word or prints something else, so the schema is wrong here. |

## Build the form index

The search reads a form index that you build once per architecture from the shipped schema. It
needs the `sass` engine (`make sass-native`) and, for searching, ripgrep (`rg`) on `PATH`:

```sh
uv run sass-isa/tools/isa_forms.py build --arch sm_120a
uv run sass-isa/tools/isa_forms.py search --arch sm_120a --q 'bf16.*e2m1'
```

On an Apple M-series laptop a build took 67 seconds for `sm_75` and 48 seconds for `sm_120a`,
wrote about 5 million forms and 0.5 to 0.65 GB per architecture, and peaked at 1 GB of memory.
The index goes to `$XDG_CACHE_HOME/cudaexplorer/isa-form-index/<arch>/` (`~/.cache` when
`XDG_CACHE_HOME` is unset), or to `$ISA_FORM_INDEX/<arch>/` when you set `ISA_FORM_INDEX`. The
viewer reads the same place, so start it with the same setting. Without an index, the button
answers with the command that builds one.

`isa_forms.py verify --arch sm_120a` then asks nvdisasm about every form and fills in the
`oracle-verified` and `DEFECT` badges. It needs nvdisasm from CUDA 13.5 and takes a few minutes.

The index is bound to the schema it was built from. When the schema changes, the search refuses
until you build again. A variant whose forms number more than the cap (4,194,304, set with
`--cap`) is left out and listed under the results, so a count is never silently short.

## Witness search

When the Encoding lab or the bit editor needs an encoding for a variant that no shipped example
covers, the viewer runs a bounded search of the schema (`sass-isa/tools/witness_search.py`, at
most 256 candidate words) and has nvdisasm certify what it finds. The lab's modifier search uses
the same search, after the shipped witness and the schema's default word, to find a starting word
for combinations no compiler emitted. A miss only means the budget ran out, not that the variant
cannot be encoded.
