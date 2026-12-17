"""kbox_help's long-form topics: ``help/<topic>.md``, a tool's docstring past
its description, ``machine`` from the GPU catalog, and the run_cubin item
schema (``kernelbox.one_off_run``'s docstring) in sections: whole, it
outgrew the client's tool-output limit."""
import functools
from pathlib import Path
from types import MappingProxyType

HELP_DIR = Path(__file__).resolve().parent / "help"


def _guide_names() -> tuple:
    """The kerneltools agent guides (kerneltools.guides.GUIDES), or only "sass" on an install
    without kerneltools, whose topic then says the guide is not installed."""
    try:
        from kerneltools import guides
    except ImportError:
        return ("sass",)
    return tuple(guides.GUIDES)


#: The topics that are kerneltools agent guides (kerneltools.guides.GUIDES), not help/*.md files.
#: Only the exact name answers one: a misspelled topic never resolves to a 32 KB guide.
GUIDES = _guide_names()

#: In resolution order: a misspelled topic resolves to the first sharing its prefix.
_ATLAS_CHAPTERS = (
    "00_index", "01_fp_alu", "02_int_bit_logic", "03_conversion_pack", "04_memory_lsu",
    "05_tensor_tma_tcgen05", "06_control_pred_sync", "07_uniform_datapath",
    "08_shuffle_warp_special", "09_system_texture_misc", "10_inline_sass_idioms",
)

ORDER = ("sass_edit", *GUIDES,
         *(f"sass_atlas.{c}" for c in _ATLAS_CHAPTERS), "sass_atlas",
         "overview", "disasm", "disassemble_kernel",
         "submit_cubin_batch", "batch_status", "batch_result", "batch_cancel",
         "precompile_kernels", "run_harness", "harness", "kernel_mode",
         "cooperative", "repeat", "numscope", "salvage",
         "l2_start", "page_side", "locality",
         "place", "metric_instances", "share_identical_cubins", "sanitizer", "coredump", "stage_blob",
         "artifact_list", "artifact_read", "artifact_delete", "agent_permissions",
         "errors", "traps", "batching", "exec_side",
         # Sections first, so "run_cubin.rep" resolves to its section.
         "run_cubin.items", "run_cubin.outputs", "run_cubin.launch",
         "run_cubin.repeat", "run_cubin.benchmark", "run_cubin.result",
         "run_cubin.gpu", "run_cubin.inputs", "run_cubin.seeds",
         "run_cubin",
         "ab", "plan", "compileiq", "profile_cubin",
         "machine", "server_status", "gpu_warm", "gpu_queue")

RUN_CUBIN_SHORT = "run_cubin"

#: ``(name, what it holds)``, each ``kbox_help('run_cubin.<name>')``.
RUN_CUBIN_SECTIONS = (
    ("items", "the contract and the item's keys: cubins or kernel_source, "
              "func_names, defines, plan, cooperative, exec_side, "
              "share_identical_cubins, launch_attrs, n, inputs, "
              "per_step_dispatch, numscope, return_compiled"),
    ("outputs", "outputs[]: spec, seed (data, zeros, pattern, staged file, "
                "page_side), return (inline, full, volume, head, none, a "
                "slice), values, expected, role (output, input, probe)"),
    ("launch", "eval_timeout_s, l2_start and warm_steps, salvage (a hang), "
               "coredump (a fault), background_stop and plan globals"),
    ("repeat", "repeat: more runs from the same buffers, determinism, a "
               "reference item, atol / rtol, digests"),
    ("benchmark", "benchmark: launches per sample, the L2 start, verify, "
                  "samples, power, phased timing, refresh_inputs, and which "
                  "number to quote"),
    ("result", "the result: outputs, compare, benchmark, gpu, input_sha256, "
               "timings, warnings, numscope, kernels, compiled, and the "
               "cooperative and launch_attrs echoes"),
    ("gpu", "which GPU runs an item, the wait for a cold one, and the "
            "clocks a result reports"),
    ("inputs", "input distributions: randn, normal, rand, uniform, randint, "
               "bernoulli, special, zeros, ones, arange, raw, file"),
    ("seeds", "output seed fills and patterns: their generator keys and the "
              "quantized fills"),
)

#: ``(section, the start of its first line)`` in docstring order; each prefix
#: starts exactly one line, and the parts cover the whole docstring.
RUN_CUBIN_PARTS = (
    ("items", "Generalized raw-cubin"),
    ("gpu", "Which GPU, and the wait for it"),
    ("items", "Payload (``run_cubin@1``)::"),
    ("outputs", '"outputs": [\n'),             # the whole line
    ("launch", '"eval_timeout_s": float?'),
    ("repeat", '"repeat": {"runs"'),
    ("launch", '"background_stop": {"output"'),
    ("benchmark", '"benchmark": {"benchtime"'),
    ("items", '"per_step_dispatch": bool?'),
    ("result", "``numscope`` adds"),
    ("gpu", "``gpu.clocks_mhz`` is ONE"),
    ("benchmark", "``benchmark.power``"),
    ("result", "``kernels`` lists"),
    ("inputs", "Input distributions"),
    ("seeds", "Output seed fills"),
    ("items", "Worked A/B:"),
)


def run_cubin_sections(doc: str) -> dict:
    """ValueError when the docstring changed under RUN_CUBIN_PARTS."""
    lines = doc.splitlines(keepends=True)
    starts = []
    for name, prefix in RUN_CUBIN_PARTS:
        hits = [i for i, ln in enumerate(lines) if ln.lstrip().startswith(prefix)]
        if len(hits) != 1:
            raise ValueError(f"run_cubin section {name!r}: {prefix!r} starts "
                             f"{len(hits)} lines of the item schema, not one")
        starts.append(hits[0])
    if starts[0] != 0 or starts != sorted(starts):
        raise ValueError("run_cubin sections: the parts are out of order")
    out: dict = {}
    for k, (name, _prefix) in enumerate(RUN_CUBIN_PARTS):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        out[name] = out.get(name, "") + "".join(lines[starts[k]:end])
    return out


def _run_cubin_topics(full: str) -> dict:
    parts = run_cubin_sections(full)
    out = {}
    for name, what in RUN_CUBIN_SECTIONS:
        out[f"run_cubin.{name}"] = (
            f"run_cubin.{name}: {what}. One section of the run_cubin item "
            "schema: kbox_help('run_cubin') lists them all; together "
            "they are the whole schema.\n\n"
            + parts[name].rstrip() + "\n")
    index = ["", "The full item schema, in sections. Each is a kbox_help "
             "topic, and several fit in one call (e.g. "
             "'run_cubin.outputs,run_cubin.benchmark'):"]
    for name, what in RUN_CUBIN_SECTIONS:
        size = len(out[f"run_cubin.{name}"].encode("utf-8"))
        index.append(f"  run_cubin.{name} (~{max(1, round(size / 1000))} KB): "
                     f"{what}")
    index.append("Together they are the whole schema; a few calls fetch it all.")
    short = (HELP_DIR / f"{RUN_CUBIN_SHORT}.md").read_text(encoding="utf-8").rstrip()
    out["run_cubin"] = short + "\n" + "\n".join(index) + "\n"
    return out


@functools.cache
def topics() -> MappingProxyType:
    from kernelbox.mcp.tools import registry
    tools = {fn.__kbox_tool__["name"]: fn for fn in registry.tool_functions()}
    out = {}
    schema = {}
    try:
        from kernelbox import one_off_run
        full = (one_off_run.__doc__ or "").strip()
    except Exception:                                    # noqa: BLE001 — advisory
        full = ""
    if full:
        try:
            schema = _run_cubin_topics(full)
        except ValueError:
            # A test fails on it; meanwhile serve it whole, so nothing is lost.
            schema = {"run_cubin": full}
    for name in ORDER:
        path = HELP_DIR / f"{name}.md"
        if name in schema:
            out[name] = schema[name]
        elif name.startswith("run_cubin"):
            continue
        elif path.is_file():
            out[name] = path.read_text(encoding="utf-8")
        elif name in GUIDES:
            # an agent guide KernelScope's help serves too: one file, in kerneltools
            try:
                from kerneltools import guides
                out[name] = guides.text(name)
            except (OSError, ImportError):               # an install without the guide
                pass
        elif name == "sass_atlas" or name.startswith("sass_atlas."):
            try:
                from kerneltools import guides
                chap = None if name == "sass_atlas" else name.split(".", 1)[1]
                out[name] = guides.sass_atlas_chapter(chap)
            except (OSError, ImportError, KeyError):
                pass
        elif name == "machine":
            try:
                from kerneltools.gpu_catalog import machine_doc
                out[name] = machine_doc()
            except Exception:                            # noqa: BLE001 — advisory
                pass
        elif name in tools and registry.long_doc(tools[name]):
            out[name] = registry.long_doc(tools[name])
    return MappingProxyType(out)
