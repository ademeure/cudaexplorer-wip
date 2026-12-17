"""Shared pieces of the op request schemas (serve/op_schemas.py): the key
builders, the keys documented once, and the launch layer."""
from __future__ import annotations

from typing import Dict, Optional

from ..abi import READBACK_PICK_DOC as _READBACK_PICK_DOC
from ..correlation import _RAW_INTERPRETATIONS as _RAW_SET

_RAW_INTERPRETATIONS = sorted(_RAW_SET)


# fast math stays unless the list names a math switch or the opt-out (rsi_core.mathmode)
_NVCC_FLAGS_DOC = 'keeps fast math by default'


def _k(type_: str, doc: str, *, required: bool = False, default=None, enum=None,
       items: Optional[str] = None, keys: Optional[str] = None,
       note: Optional[str] = None) -> dict:
    """One documented request key. ``type_`` is a JSON type or several joined by
    ``|``; ``items`` an array's element type; ``keys`` an object value's closed
    vocabulary (``"module:ATTR"`` of this package, ``"..module:ATTR"`` of
    lineinfo_split, documented in ``NESTED_DOCS``). ``note`` is
    what the one-line doc has no room for, served by help and GET /api/ops but
    never by tools/list."""
    out = {"type": type_, "doc": doc}
    if note is not None:
        out["note"] = note
    if required:
        out["required"] = True
    if default is not None:
        out["default"] = default
    if enum is not None:
        out["enum"] = list(enum)
    if items is not None:
        out["items"] = items
    if keys is not None:
        out["keys"] = keys
    return out


# ktime's ``warps`` beyond its one-line doc (nothing an agent read named
# the ranges); the refusals are ``direct.filter_why``'s
_KTIME_WARPS_NOTE = (
    "capture_mode \"direct\": warps.cta_ranges / warp_ranges (up to 4 inclusive ranges "
    "of linear CTA ids / global warp indices) or one warps.ctas range shrink the record "
    "and raise the firing log's K (loops \"immediate\": K entries per warp, shared by "
    "the points it logs). Membership does not change what a captured warp records: the "
    "other warps run the compiler's own code (a dual copy), or store into a spread "
    "discard area where that refuses, so the capture's overhead can differ with and "
    "without a filter. "
    "max_warps, warp_in_cta and tail_ctas refuse in direct mode. ktime {check: true} says both "
    "sizes with and without the filter (facts.record_bytes, facts.log_k) and names a "
    "range that fits the budget")

# run's ``readback_storage`` beyond its one-line doc (mcp_exec._selects, AUTO_WHOLE_BYTES)
_READBACK_STORAGE_NOTE = (
    "Absent, it is \"auto\" (a named same_as run's is \"full\"). \"auto\" keeps every buffer whole while "
    "the run's buffers total under 1 MiB, and from 1 MiB reads back only the selected elements, "
    "sliced on the GPU (a single run's outputs up to 64 MiB still hashed whole), so other digests may "
    "be null. \"selected\" reads as \"auto\" does, "
    "but its .h5 keeps only what comes back, with no rest staged for a later fetch. "
    "\"auto\" reads whole on a KernelBox that does not slice returns on the GPU "
    "(run_cubin_return_bounded) or did not answer its capability probe, and a compare on one that "
    "cannot compare whole buffers on the GPU (run_cubin_reference_compare). "
    "\"full\" copies and hashes every buffer whole: it gives whole-buffer digests, a same_as "
    "baseline and an .h5 that grows past the selection, and costs seconds for GiB buffers. A named "
    "same_as run with storage that selects is refused before the GPU (same_as \"auto\" reads the "
    "default's output digests). A plan's [expected], a "
    "compare and the bench check judge whole buffers whatever the storage (a packed buffer's "
    "compare only as far as it is read back). The reply's readback_storage says what was asked "
    "and used.")

# ktime's ``log_k`` beyond its one-line doc (the read-back budget sized K, so a budget
# raised for the outputs' share raised K too)
_KTIME_LOG_K_NOTE = (
    "the firing log's entries per warp, fixed: never refit to the read-back budget. "
    "A record that cannot hold it refuses (ktime_no_budget) naming the largest "
    "log_k that fits and a warps range that keeps it. Without it K is the largest "
    "whose log fits half the read-back budget (readback_bytes), which the numeric "
    "gate's outputs share: raising readback_bytes for the outputs raises K too, and "
    "log_k keeps it")

# Keys meaning the same in every op, documented once (GET /api/ops
# `shared_keys`, the MCP instructions). Launch keys layer: request > launch plan
# > stored launch spec > defaults (docs/LAUNCH_PLAN.md).
SHARED_KEY_DOCS: Dict[str, str] = {
    "input_checks": "with compare: {seeds: 3, nonfinite: 3, seed?}; your inputs, then 0..16 "
                    "fresh random seeds, then one set with 0..96 NaN/Inf values per float input; "
                    "every set must pass, every element compared. {only: {seed, nonfinite?}} "
                    "runs that one set instead of your inputs, and its data is what is saved",
    "name": "the artifact: a scratch kernel, or a project target's artifact",
    "verify": "For the source map, full proves the split build matches the original. "
              "Manual defers that proof. Quick uses one split build for line placement only. "
              "Off uses nvcc's original line map.",
    "function": "the kernel: an extern \"C\" name or its mangled symbol",
    "patch_id": "a recorded SASS patch. 0 = the cubin the compiler made, on an inline SASS build "
                "its marker twin, which no run measures (marker_twin_not_runnable). With none, a run "
                "measures the original, or an inline SASS build's active apply (or the edit of it "
                "on top of the stack), and its reply's "
                "patch_id names which",
    "expect_version": "the saved state (v_…) you expect to measure; another build refuses, "
                      "code subject_moved",
    # documented once to keep tools/list small
    "check": "ktime: true is the fast CPU scan, in seconds: each blocker at its file:line, the free "
             "registers and a request that runs; \"full\" adds ptxas's schedule, the register plan "
             "and the shard estimate (about a minute at 17K rows). Neither builds or runs",
    "fast_function": "phased: the function on screen, which phase A's first view may hold alone",
    "panes_if_changed": "inline_artifact: leave out the panes equal to the build's parts view",
    "fast_sections": "with fast_function: the sections of it phase A's first view keeps",
    "inline_slice": "inline_artifact: {function, sections}, the artifact_slice reply in its place",
    "same_as_outputs": "with same_as: compare only these output names; every input "
                       "both runs have by name must match, one run's own inputs "
                       "are listed (inputs_only_in)",
    "id": "a project id",
    # ktime's run reads (ktime_get, ktime_report, ktime_diff), documented once to keep tools/list small
    "summary_only": "ktime, ktime_get: only the summary and point table",
    "warp_format": "ktime, ktime_get: json, or columns-v1, which pages the warps",
    "warps_page": "ktime, ktime_get: {offset, limit} of the warps; columns-v1 by default",
    "run_a": "ktime_diff: side A, the same key as run_id",
    "run_b": "ktime_diff: side B, the same key as ref_run_id",
    "normalize": "ktime_diff: none (default), clock (each side's us at its own measured SM clock, "
                 "and the delta in us) or total (each point's share of its own run's kernel cycles)",
    "group_by": "ktime_report: warp_in_cta, sm, die or cluster_rank (each top point's waits per "
                "group: n, mean, p50, p90, p99 in cycles and us), or mark (each mark's steps to the "
                "warp's next mark)",
    "grid": "grid dims [x, y, z], 32 or \"8,4\"; x may be \"num_sms\" or \"N*num_sms\"",
    "block": "block dims [x, y, z], 32 or \"8,4\"",
    "shmem": "dynamic shared-memory bytes per block",
    "smem": "alias of shmem",
    "args": "per-parameter overrides by index or name: {\"2\": {\"count\": N} | {\"value\": V}}",
    "input": "input fills: {seed, pattern, value, per_buffer: {index or name: {pattern, seed}}}, "
             "merged over the plan's (or the record's) per key and per buffer; "
             "measured per_buffer patterns: sm_side and sm_supplemental (u8, 256 "
             "bytes, the serve's probe), page_side (u8, + buffer: the NAME of the buffer it "
             "describes; length derived) and side_hash (u32, n=1), the last two "
             "measured by the worker on the run's own buffers before the first "
             "launch; per_buffer {artifact: <handle>} fills a buffer on the worker from what "
             "put_artifact staged",
    "dims": "named dims {name: int | expression} for the signature-derived "
            "launch (no plan, or plan: false); with a plan it refuses "
            "(dims_needs_plan): pick a [shapes.<name>] point with shape, or edit "
            "the plan's [dims]",
    "gpu_type": "the boundary's GPU label (default: status execution.gpu_type)",
    "plan": "true: the artifact's launch plan (plan {name, function} shows it), "
            "evaluated first "
            "when missing or stale (the reply's plan_evaluated says why; one that "
            "cannot be evaluated refuses, code plan_unevaluated); false: the stored "
            "launch on purpose; \"<name>\": the function's named plan "
            "<fn>@<name>.toml (\"main\" = <fn>.toml); {project, target[, name]}: "
            "that target's plan (a named plan not there refuses, code "
            "plan_not_found; a plan unlike the kernel's signature refuses, "
            "plan_signature_mismatch). The reply's launch_plan is {name, hash8, shape}",
    "shape": "run one [shapes.<name>] point of the plan: counts, geometry, scalars, "
             "fills and expected values follow it (default: the plan's default_shape); "
             "an unknown one refuses, code shape_not_found",
    "plan_name": "plan ops: one of the function's named plans, <fn>@<name>.toml (absent "
                 "or \"main\": <fn>.toml); copy_from \"<fn>@<name>\" copies one; the "
                 "read's plans lists them",
    "stored_launch": "use the artifact's stored launch spec",
    "timeout": "seconds before the GPU run is killed",
    "cooperative": "a cooperative grid launch (grid.sync)",
    "program": "a program plan of the project: [buffers] plus [[steps]] across its "
               "targets, run as one chain (help {topic: \"loop\"})",
    "wait_s": "seconds, 0..900; then {pending, id} for run_status / run_result. Over "
              "~60 s a client drops the reply",
    "cubins": "with dry_run \"submit\": \"ref\" ships each cubin as a staged "
              "{file, sha256} ref on this serve's KernelBox (default \"inline\": base64)",
    "phased_timing": "the Timing tab's phased-timing choice (\"plan\", \"off\" or custom "
                     "settings); agents use bench.phased",
    "download_files": "the page saves the run's .h5 or the profile's .ncu-rep as it arrives; on a "
                      "server that keeps nothing, the profile's report comes back only with it",
    "l2_start": "the L2 state the GPU launches start from: full-clean (default), "
                "full-dirty, warm (the kernel's own previous run) or none",
    # KernelBox's submit_cubin_batch placement_wait_s, sent only where it is listed
    "placement_wait_s": "seconds this request's GPU work may wait for Modal to start a GPU, "
                        "above 0 and at most 1800 (default: KernelBox's, 300)",
    "boundary": "which KernelBox server this request's GPU work goes to "
                "(a boundaries.json name; default: the serve's)",
    "lock_wait": "seconds to wait while another request on the same kernel runs (one at "
                 "a time: the kernel's lane) before a 409 busy (0..60)",
    "req_id": "the caller's own id for this request (up to 64 chars), shown "
              "in status lanes.pending",
    "cancel_id": "the caller's id for the requests one cancel should stop (up "
                 "to 64 chars): every request of one user action carries it, "
                 "and cancel {cancel_id} (POST /api/cancel) stops them and "
                 "refuses the later ones",
    # the posted SASS listing of sass_banks / sass_pipe, by flow idx
    "ic": "row encodings (hex), by flow idx",
    "rw": "the function's flow.rw",
    "regs": "the function's flow.regs",
    "edges": "the function's flow.edges",
    "expected": "check outputs against the plan's [expected] (false skips it)",
    "ref": "compare's side 0: \"ref\" (the pin), \"stated\", v_… or patch:…",
    "pin_words": "inline_sass: pin scheduled words back to __sass__ blocks "
                 "(true|\"single_instance\"|\"stalls_only\"|\"scoreboards_only\")",
    "single_instance_only": "inline_sass_words: skip whole any __sass__ block with != 1 shipped instance",
    "mode": "mode selector (inline_sass preset, or inline_sass_words pin mode: full|stalls_only|scoreboards_only)",
    "block_line": "sass_pipe: source line of a __sass__ block to scope automatically (even in huge kernels)",
    "instance": "sass_pipe: which shipped instance of the __sass__ block (0-based, default 0)",
    "src_lines": "sass_pipe: [lo, hi] inclusive source lines to resolve onto covering SASS blocks",
    "loop_iters": "sass_pipe: replay the selected slice back-to-back 1..8 times carrying scoreboards",
    "perspectives": "sass_pipe: evaluate L1/L2/DRAM, stall-hides, and multi-warp SM perspectives in one call",
    "save_tsv": "sass_pipe: write full untruncated TSV to disk (returning tsv_path) even when small",
    "tsv_path": "sass_pipe: optional destination path inside workspace for TSV spillover output",
}


def _s(type_: str, **kw) -> dict:
    """A key with its SHARED_KEY_DOCS meaning."""
    return _k(type_, "", **kw)


def with_shared_docs(keys: Dict[str, dict]) -> Dict[str, dict]:
    """``keys`` with each shared key's doc filled in (the catalog's form)."""
    return {key: dict(k, doc=k.get("doc") or SHARED_KEY_DOCS.get(key, ""))
            for key, k in keys.items()}


# the dispatcher's transport keys (validate.TRANSPORT_KEYS), in every op's schema after its own
TRANSPORT_KEY_TYPES: Dict[str, dict] = {
    "boundary": _s("string"),
    "lock_wait": _s("number"),
    "req_id": _s("string"),
    "cancel_id": _s("string"),
}


#: the launch layer every GPU verb accepts (docs/LAUNCH_PLAN.md)
LAUNCH_KEYS: Dict[str, dict] = {
    "grid": _s("array|integer|string", items="integer|string"),
    "block": _s("array|integer|string", items="integer"),
    "shmem": _s("integer"),
    "args": _s("object"),
    "input": _s("object"),
    "gpu_type": _s("string"),
    "stored_launch": _s("boolean", default=True),
    "plan": _s("boolean|string|object", default=True),
    "shape": _s("string"),
    "timeout": _s("number"),
}

_SUBJECT = {
    "name": _s("string", required=True),
    "function": _s("string", required=True),
    "patch_id": _s("integer"),
}
#: the CompileIQ campaign's subject and settings (serve/compileiq_ops.py)
_CIQ_ID = _k("string", "a campaign id", required=True)
_CIQ_SUBJECT = {
    "name": _k("string", "the artifact to tune", required=True),
    "function": _s("string", required=True),
    "version_id": _k("string", "the version to tune"),
    "gpu_type": _k("string", "a GPU on that server"),
}
_CIQ_SETTINGS = {
    "budget": _k("object", "{trials, seconds, holdout_rounds, min_speedup}"),
    "search_space": _k("object", "{pool_size, generations, mutate_rate, ...}"),
    "bandwidth": _k("object", "{bytes_per_launch, peak_gbps, basis}"),
}

# stored-run readers take `name` or `run_id`, and `function` as a filter
_RUN_ID = _k("string", "a stored run (rn_…)")
_NAME_OR_RUN = _k("string", "the artifact")
_FUNCTION_FILTER = _k("string", "a kernel filter")
#: request keys ktime and sass_trace share beyond the launch layer
_GPU_RUN_KEYS = {
    "smem": _s("integer"),
    "dims": _s("object"),
    "cooperative": _s("boolean", default=False),
    "total_timeout": _k("number", "whole-request seconds"),
    "readback_bytes": _k("integer", "result byte budget"),
    "keep_work": _k("boolean", "keep scratch files", default=False),
    "l2_start": _s("string"),
}
# a SASS trace page's keys (sasstrace/page.py): filters cut before the page
_SASS_PAGE_KEYS = {
    "format": _k("string", "records: columns, rows or text (jsonl, table, csv)",
                 enum=["columns", "rows", "jsonl", "table", "csv"], default="columns"),
    "dest": _k("string|array", "filter: destinations, R12,UR4,P0"),
    "rows": _k("string|array", "filter: [lo, hi) rows or \"0x..:0x..\" pcs"),
    "opcode": _k("string|array", "filter: opcodes, LDG keeps LDG.*"),
    "as": _k("string", "R/UR words as numbers",
             enum=["auto", "hex", "u32", "i32", "f32", "f16x2", "bf16x2"]),
    "collapse_uniform": _k("boolean", "one value for all-equal lanes", default=False),
    "document": _k("boolean", "false: without per-row tables"),
}
#: a saved state measured alone, never the working copy (serve/look_measure.py)
_LOOK_KEY = _k("string", "a saved state's frozen build (v_…)")
# the state the held cubin must be, else the request refuses subject_moved (serve/expect_version.py)
_EXPECT_KEY = _s("string")
_FAST_FUNCTION = _s("string")
# the caller holds the build's whole parts view (the web UI): artifact_json names what it leaves out
_PANES_IF_CHANGED = _s("boolean")
_FAST_SECTIONS = _s("array", items="string")
_INLINE_SLICE = _s("object")
# a build's Run sent after its reply (serve/run_preboot.py), on recompile and project_build
_RUN_FOLLOWS = _k("object",
                  "a Run follows the reply: {function, gpu_type?, stored_launch?}, as the Run will send them",
                  note="stored_launch is false when the Run leaves the kernel's launch record out. "
                       "With KSCOPE_RUN_PREBOOT=1 on the serve, the GPU that Run will get (its gpu_type, else "
                       "its plan's, its launch record's unless stored_launch is false, or its project's, else "
                       "the default) boots while the build compiles; a build that fails, or whose Run never "
                       "comes, still bills the boot. "
                       "A Run that names no function boots nothing, a project's too: the plan is kept by "
                       "function, and project_run refuses a Run without one.")
# a build's verify mode (serve/recompile_prepare.py, docs/VERIFY_MODES.md): the one list a request's check, the
# serve's setting and the op schemas read
VERIFY_MODES = ("full", "quick", "manual", "off")
#: the modes whose build proves nothing, because the SASS shown is nvcc's compile of the source as written,
#: each with the build keyword that asks pipeline.build_artifact for it
NO_PROOF_MODES = {"off": "verbatim", "quick": "quick"}
_VERIFY = _s("string", enum=list(VERIFY_MODES))
# launch keys a run takes beyond LAUNCH_KEYS (sassrun, project_run, an edit's `run`)
_RUN_EXTRA = {
    "dims": _s("object"),
    "cooperative": _s("boolean"),
    # the plan's bench keys, one list (plan_eval.BENCH_KEYS), whose bounds the bench check quotes
    "bench": _k("boolean|object", "time it: true or bench keys; phased needs a KernelBox with "
                "phased timing", keys="..plan_eval:BENCH_KEYS"),
    "phased_timing": _s("string|object"),
    # the tools list carries the doc, not the note: compare sits in three tools' schemas
    "compare": _k("boolean|string", "A/B vs ref", default=False,
                  note="side 0 is ref, else the original. \"summary\": every buffer the run writes is judged on the GPU server against "
                       "side 0's, read back or not (max_abs_diff, rms_err, and argmax_match per row "
                       "of a buffer the plan shapes 2-D); a buffer it could not judge reads "
                       "unverified"),
    "ref": _s("string"),
    "numscope": _k("boolean", "with compare: ULP evidence", default=False),
    "remember": _k("boolean", "remember this launch", default=True),
    "readback": _k("string", "glimpse or full captures",
                   enum=["head", "all"], default="head"),
    "readback_elements": _k("object", _READBACK_PICK_DOC),
    "readback_storage": _k("string", "whole buffers and digests: auto keeps them under 1 MiB in "
                           "total, full always", enum=["auto", "selected", "full"],
                           default="auto", note=_READBACK_STORAGE_NOTE),
    "capture": _k("string", "which roles get full data", enum=["both", "outputs"],
                  default="both"),
    "session": _k("boolean", "local batch session"),
    "download_files": _s("boolean", default=False),
}
#: the subject of the /api/plan* and /api/plan_header* ops
_PLAN_SUBJECT = {
    "name": _s("string"),
    "function": _s("string", required=True),
    "project": _k("string", "a project id"),
    "target": _k("string", "the project's target"),
}
_PLAN_FORMAT = _k("string", "the plan language", enum=["toml", "python"])
#: which of the function's plans (docs/PLAN_SWEEPS.md S1)
_PLAN_NAME = {"plan_name": _s("string")}
_NAME = _s("string", required=True)
_ID = _s("string", required=True)
_H5_PATH = _k("string", "the .h5/.pt file; a run's: its reply's h5_path", required=True)
_H5_DATASET = _k("string", "the key; a run's output: out_<param name>", required=True)
_TOL = {"atol": _k("number", "absolute tolerance", default=1e-5),
        "rtol": _k("number", "relative tolerance", default=1e-5)}
_ENTRY = _k("string", "name, target::name or symbol", required=True)
_TARGET = _k("string", "the target")
_DIMS3 = {"grid": _k("array|integer|string", "grid dims (default [1, 1, 1])",
                     items="integer"),
          "block": _k("array|integer|string", "block dims (default [32, 1, 1])",
                      items="integer")}
# short, because it is in two tools of the default menu, whose run key lists every key it takes
_RUN_BAG = "run the patch (run tool keys)"
