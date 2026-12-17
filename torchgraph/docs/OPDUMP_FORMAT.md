# The torchgraph op dump (`torchgraph-opdump@2`)

`torch_graph.op_dump.dump_grouped_tensors` writes an HDF5 file holding the
tensors of the selected ops (all of them by default; `nodes=`, `pattern=`,
`module=`, `category=` and `lines=` narrow it), grouped by source line,
module or op, plus the ops themselves as records. A value the capture
dropped under `TORCH_GRAPH_RECORD_LIMIT_BYTES` has no dataset. `tg_opdump` (numpy + h5py; `torch` only in
`to_torch`) is the one reader. kernelbox (`h5.load_graph`), kernelscope
(`h5x`), numscope (`ingest`), the kbox renderer (`torch_graph.kbox_render`)
and the visualizer all go through it. It also reads `torchgraph-opdump@1`,
the format before 2026-09.

```python
import tg_opdump
with tg_opdump.open("model_ops.h5") as d:         # UnknownFormat if not a dump
    d.version, d.sections                         # 2, ["forward/line", ...]
    for g in d.groups("forward", "line"):         # Group records
        for op in g.ops:                          # Op records
            op.name, op.call, op.args, op.kwargs, op.outputs
    info = d.info("fw__addmm")                    # true dtype, encoding, strides
    values = d.array("fw__addmm")                 # decoded numpy values
    t = d.tensor("fw__addmm")                     # bit-exact torch tensor
```

## Layout

| Path | Holds |
|---|---|
| `/_meta` attrs | `format = "torchgraph-opdump@2"`, `sections` (labels), `num_groups`, `graph_code`, `primal_map` (JSON); fw+bw dumps add `graph_codes`, `tensor_namespace_version = 1`, `tensor_namespace_prefixes` (`{"forward": "fw__", "backward": "bw__"}`); `collided_names` (JSON, empty since namespacing) |
| `/_meta/records` | one uint8 dataset, gzip: the UTF-8 JSON `{"sections": {label: [group, ...]}}` |
| `/tensors/<key>` | each tensor once. Attrs: `torch_dtype`, `stored_as` (absent = native), `original_name`, `shape`, `strides`, `is_contiguous`, `stat_*`, source/module fields |
| `/<label>/<group>/...` | hard links into `/tensors` (`input::fp32::4x16___x`), for browsing in h5web only; no reader parses these names |

Section labels: `"<kind>/<strategy>"` for a forward+backward dump
(`forward/line`); `"<strategy>"` or `"groups"` for one graph. A one-graph
label carries no kind: `Dump.groups(section, strategy)` takes it from the
caller (`"optimizer"` for an optimizer capture).

## Records

A group: `name` (its H5 key; `/` becomes `|`), `module_path`, `module_type`,
`source_file`, `source_line`, `source_code`, `node_names`,
`all_node_names`, `kernel_code`, `kernel_type`, `links` (browse link name ->
`/tensors` key) and `ops`. `Group.inputs` (names read before the group
produces them) and `Group.outputs` are derived from the ops.

An op: `name`, `call` (a Python callable path: `torch.ops.aten.addmm.default`,
`torch.ops.prims.fma.default`, `operator.getitem`), `args`, `kwargs`,
`outputs`, and its browse subgroup: `key` (`"0_addmm"`, or `null` for an op
the tree hides, e.g. a view under `hide_views`), `target` (`aten::addmm`),
the source/module fields and its `links`. `ops` holds every call node of
the group in graph order, hidden views included, so a replay is complete.

Arguments are tagged JSON. Plain JSON is a literal: `null`, `true`, ints,
finite floats (`-0.0` included), strings, and lists. Tags:

| Tag | Value |
|---|---|
| `{"ref": "add_3"}` | another tensor, by FX name |
| `{"tuple": [...]}` | a tuple |
| `{"float": "inf" \| "-inf" \| "nan"}` | a non-finite float |
| `{"dtype": "bfloat16"}` | `torch.bfloat16` |
| `{"device": "cuda:0"}` | `torch.device("cuda:0")` |
| `{"memory_format": "channels_last"}`, `{"layout": "strided"}` | those torch enums |
| `{"repr": "slice(0, 1, None)"}` | anything else, as its `repr`, printed verbatim |

`tg_opdump.v1.render_line` prints an op in Python (the renderer's single
spelling). A `.pt` dump carries the same dict under `payload["records"]`.

## Tensor storage

`stored_as` is a closed vocabulary; `tg_opdump.format.decode` is the only
place that interprets it and refuses anything else (`UnknownEncoding`).

| `stored_as` | Stored | True dtype |
|---|---|---|
| (absent) | native values | `torch_dtype`, else the stored dtype |
| `float32_from_bfloat16`, `float16_from_bfloat16` | exact values | bfloat16 |
| `float32_from_float16` | exact values | float16 |
| `float16_lossy_from_bfloat16`, `float16_lossy_from_float32` | rounded values | bfloat16, float32 |
| `float32_rounded_bf16` | values rounded to bf16 precision | float32 |
| `raw_uint8_from_<dtype>` | the tensor's bytes (fp8 formats, int8, uint8, bool, any 1-byte dtype) | `<dtype>` |

`decode` returns values in the true dtype when numpy has it, and float32
for bf16 and the fp8 formats (fp8 through 256-entry tables checked against
torch on every code). Raw bytes of any other dtype numpy lacks (e.g.
`float4_e2m1fn_x2`) raise `UnknownEncoding` in `decode`; `to_torch` still
reads them. `to_torch` is bit-exact (`.to` for widened floats, `.view` for
raw bytes). `TORCH_GRAPH_DUMP_FP16_SAFE=1|aggressive|f32round` selects the
16-bit spellings; `TORCH_GRAPH_DUMP_PORTABLE=1` uses plain gzip instead of
Blosc2 (h5web can read it).

## Version 1

A v1 file has `/_meta` and `/tensors` but no `_meta.format`. Its ops live
as `replay_script` text attributes, one statement per line,
`outputs["x"] = call(args)`, plus a `/scripts` copy. `tg_opdump.v1` parses
them with `ast` into the same records (the v1 spelling
`torch._ops.prims.prims::fma` becomes `torch.ops.prims.fma.default`); a
line outside that grammar raises `V1Unsupported` naming the group. For
readers that still parse the text (an external tool's `extract.py`, for one),
`dump_grouped_tensors(..., replay_scripts=True)` also writes the v1
attributes next to the records. The v1 writer also stored
`uint16/32/64` as `float32_from_<dtype>`; v2 stores them natively.

Tests: `torchgraph/tests/test_tg_opdump.py` (decode, tables, v1 grammar),
`test_opdump_records.py` (v2 records equal the v1 adapter's on the golden
fixtures) and `test_opdump_golden.py` (renderer, replay values, decoders,
visualizer node map on both versions).
