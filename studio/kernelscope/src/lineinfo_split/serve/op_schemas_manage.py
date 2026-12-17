"""Request schemas of the remaining ops: CompileIQ, catalog, edits, plans,
H5, projects, history and store (serve/op_schemas.py)."""
from __future__ import annotations

from typing import Dict

from rsi_core.optimize_features import FEATURES as _OPT_FEATURES

from . import kernel_templates as _KT
from ..retention import DEFAULTS as _RETENTION
from ..inline_sass.bind import ON_PRESSURE as _IS_PRESSURE
from ..inline_sass.syntax import BLOCK_SCHED_MODES as _EDIT_PRESETS, SCHED_MODES as _IS_MODES
from .inline_sass_ops import (_PRED_LIVE_OUT as _IS_PRED_LIVE_OUT,
                              _SB_SCOPES as _IS_SB_SCOPES,
                              _VERIFY_MODES as _IS_VERIFY)
from .guest_build import GUEST_ARCHES as _GUEST_ARCHES
from .latency_ops import _OPTIONAL_SECTIONS as _LAT_SECTIONS
from .runs_ops import FORMATS as _RUNS_FORMATS, KINDS as _RUN_KINDS
from .op_schema_keys import (LAUNCH_KEYS, VERIFY_MODES, _FAST_FUNCTION, _FAST_SECTIONS, _INLINE_SLICE, _PANES_IF_CHANGED,
                             _CIQ_ID, _CIQ_SETTINGS, _CIQ_SUBJECT,
                             _DIMS3, _ENTRY, _FUNCTION_FILTER, _H5_DATASET,
                             _H5_PATH, _ID, _NAME, _NAME_OR_RUN,
                             _NVCC_FLAGS_DOC, _PLAN_NAME, _PLAN_SUBJECT,
                             _RAW_INTERPRETATIONS, _RUN_BAG, _RUN_EXTRA, _RUN_FOLLOWS,
                             _SUBJECT, _TARGET, _TOL, _VERIFY, _k, _s)

# a project run's or trace's: the mode of the build an unbuilt target takes first (project2.admit_project_target)
_AUTO_BUILD_VERIFY = _k("string", "verify mode if an unbuilt target builds first",
                        enum=list(_VERIFY["enum"]),
                        note="As project_build's verify. Absent: the mode the target was last built in, "
                             "else the serve's.")

# one edit's own preset (rsi_core.sched_presets): the most specific level. The lowerings are the aggressive presets
# (the UI's label, in full in the inline_sass help topic); tools/list is at its byte ceiling and a key's doc at its
# 100 characters, so the doc is the names alone.
_EDIT_SCHED_DOC = (", ".join(p for p in _EDIT_PRESETS if p in _IS_MODES)
                   + "; aggressive: " + ", ".join(p for p in _EDIT_PRESETS if p not in _IS_MODES))
_RESCHED_SCHED_DOC = "Choose " + ", ".join((*_IS_MODES, "hardware")) + "."
# the optimizer's switches, from the one table the page and the command line read too
_FEATURES_DOC = "boolean switches " + ", ".join(f.name for f in _OPT_FEATURES)
_FEATURES_NOTE = "; ".join(f"{f.name} (default {'on' if f.default else 'off'}): {f.help}" for f in _OPT_FEATURES)
_RESCHED_SCHED_NOTE = ("Old names work (exact_safe is nvidia_mimicry). The default comes from the serve's "
                       "sched_default, then KG_SCHED_DEFAULT, then nvidia_mimicry. The reply's "
                       "sched.preset and sched.source say what ran and where it came from.")
_EDIT_SCHED_NOTE = ("Old names work (exact_safe is nvidia_mimicry, unsafe_measured nvidia_mimicry+rows). "
                    "Absent: the serve's sched_default, then KG_SCHED_DEFAULT, then nvidia_mimicry; a "
                    "text edit whose changed rows are all pinned then runs exact and the hazard gate judges "
                    "it. The reply's sched.preset and sched.source say what ran and where it came from. An "
                    "aggressive preset schedules tighter than NVIDIA does (help inline_sass); when the scheduler "
                    "reports such pairs, the reply carries them as sched_aggressive.")

MANAGE_SCHEMAS: Dict[str, dict] = {
    "rebuild": {
        "summary": "rebuild items without measuring",
        "request": {"items": _k("array", "name and optional version_id", required=True),
                    "original": _k("string", "restore builds today's shipped text; update or none rebuilds it "
                                   "as it is", enum=["restore", "update"]),
                    "verify": _k("string", "every item's verify mode; absent: each keeps the one it was built in",
                                 enum=list(VERIFY_MODES))},
        "reply": "ok, rebuilt [{name, ok, version_id}]",
    },
    "artifact_delete": {
        "summary": "delete a scratch artifact",
        "request": {"name": _NAME,
                    "dry_run": _k("boolean", "list what would go", default=False),
                    "expect_fingerprint": _k("string", "the dry run's fingerprint")},
        "reply": "ok, deleted {name, family, counts}, failed; dry_run: would_delete "
                 "{fingerprint, family, counts, bytes}",
    },
    "kernel_delete": {
        "summary": ("delete a kernel that only MCP requests made and changed, with its versions, runs, "
                    "plans, __ref twin and copies: dry_run: true first, then expect_fingerprint"),
        "request": {"name": _NAME,
                    "scope": _k("string", "what goes", default="kernel",
                                enum=["kernel", "version", "old_versions"]),
                    "version_id": _k("string", "scope version"),
                    "dry_run": _k("boolean", "plan only: what would go, its fingerprint and would_refuse",
                                  default=False),
                    "expect_fingerprint": _k("string", "the dry run's fingerprint, to delete")},
        "reply": "ok, stage, fingerprint, plan {counts, members, bytes, family, notes}, would_refuse "
                 "{code, error, hint}; deleted {counts}, family, failed",
    },
    # CompileIQ (serve/compileiq_ops.py): every op takes the transport key
    # `boundary` (which KernelBox server); the campaign runs there.  A
    # campaign belongs to the user it was started for: the campaign verbs
    # answer 404 unknown_campaign for any other, and list shows only theirs
    "compileiq_servers": {
        "summary": "the KernelBox servers that offer CompileIQ",
        "request": {"fresh": _k("boolean", "skip the 5-minute cache",
                                default=False)},
        "reply": "ok, servers [{name, label, offered, available, version, reason, "
                 "error}], suggested, hint",
    },
    "compileiq_prepare": {
        "summary": "freeze a CompileIQ campaign request",
        "request": {**_CIQ_SUBJECT, **_CIQ_SETTINGS},
        "reply": 'ok, request, gpu_type, version_id',
    },
    "compileiq_start": {
        "summary": "start a CompileIQ campaign",
        "request": {**_CIQ_SUBJECT, **_CIQ_SETTINGS},
        "reply": "ok, campaign_id, status, gpu_type",
        "next": "POST /api/compileiq_status {campaign_id, after} about once a second",
    },
    "compileiq_status": {
        "summary": "a CompileIQ campaign's progress",
        "request": {"campaign_id": _CIQ_ID,
                    "after": _k("integer", "trials already read (the cursor)",
                                default=0)},
        "reply": "the kernelbox/compileiq@1 record: status, best, trials (<=64), "
                 "trial_count, next_cursor, terminal",
    },
    "compileiq_list": {
        "summary": "your recent CompileIQ campaigns",
        "request": {"limit": _k("integer", "at most this many, newest first",
                                default=100)},
        "reply": "ok, campaigns [{campaign_id, label, status, created_at, gpu_type, "
                 "outcome, provenance}]",
    },
    "compileiq_cancel": {
        "summary": "stop a CompileIQ campaign",
        "request": {"campaign_id": _CIQ_ID},
        "reply": "ok, campaign_id, status, cancelled",
    },
    "compileiq_result": {
        "summary": "a CompileIQ campaign's evidence",
        "request": {"campaign_id": _CIQ_ID,
                    "include_request": _k("boolean", "also the frozen request",
                                          default=False)},
        "reply": "the record plus winner {acf_b64, cubin_b64, sha256s, apply}",
    },
    "compileiq_apply": {
        "summary": "apply a validated CompileIQ winner as a patch",
        "request": {"name": _NAME, "function": _SUBJECT["function"],
                    "campaign_id": _CIQ_ID},
        "reply": "ok, patch_id, version_id, stack, history",
    },
    "compileiq_validate": {
        "summary": "re-validate a campaign's best candidate",
        "request": {"campaign_id": _CIQ_ID,
                    "budget": _k("object", "{seconds, holdout_rounds, min_speedup}")},
        "reply": "ok, campaign_id",
    },
    # THE CATALOG (serve/catalog_ops.py, docs/CATALOG.md)
    "agent_workspace": {
        "summary": "Create or read a persistent, unbuilt agent workspace. No compile or GPU run.",
        "request": {
            "id": _k("string", "Read an existing workspace by project id; send alone"),
            "name": _k("string", "New project name; existing names refuse"),
            "files": _k("object", "Optional {relative path: source}; absent creates a minimal CUDA kernel"),
            "main": _k("string", "Main CUDA source path"),
            "function": _k("string", "CUDA entry name; defaults to name"),
            "gpu_type": _k("string", "Required GPU for a new workspace"),
        },
        "reply": "manifest, project and unbuilt source view; the browser writes and attaches the local folder",
        "next": "In the UI choose New > Agent workspace, or attach a folder with kscope-workspace.json",
    },
    "kernel_new": {
        "summary": ('create a scratch kernel; an existing name returns a free name. '
                    'Fast math is enabled by default.'),
        "request": {
            "name": _k("string", "the new name (A-Za-z0-9_-)",
                       required=True),
            "template": _k("string", "the template (without source)",
                           enum=list(_KT.TEMPLATES), default=_KT.DEFAULT_TEMPLATE),
            "source": _k("string", "the .cu text"),
            "files": _k("object", "{relpath: text}, with main"),
            "main": _k("string", "with files: the main .cu"),
            "copy_from": _k("string", "inherit its build and plans (no source: its text too)"),
            "arch": _k("string", "target arch (default: the serve's)"),
            "gpu_type": _k("string", "build for this GPU's arch"),
            "nvcc_flags": _k("array", _NVCC_FLAGS_DOC, items="string"),
            "defines": _k("object", "{NAME: value} preprocessor defines "
                                    "(use this, not -D in nvcc_flags)"),
            "verify": _VERIFY,
            "dry_run": _k("boolean", "check only; build nothing", default=False),
        },
        "reply": "the recompile reply (ok, name, arch, verified, version_id) plus "
                 "created, start, copied_from, plan_saved {function, path, generated} "
                 "(a template that ships no plan gets its generated default saved, "
                 "generated: true), plans_saved (a tutorial template's other functions) and "
                 "inline_sass_patch {patch_id, verification} for a template that "
                 "ships one (posted __sass__ blocks, as in a copy, are patched too: "
                 "a refusal there keeps the kernel, with inline_sass_patch.ok false "
                 "and a warning, and over MCP the reply's ok is false with build_ok true); a taken name is code name_taken, a template this "
                 "serve cannot patch is template_unavailable, a shipped plan that "
                 "does not resolve is template_plan; a refused template whose "
                 "rollback cannot delete keeps the kernel whole: created true and "
                 "rollback {done, error, left}",
        "next": "POST /api/plan {name, function} reads its launch plan",
    },
    "kernel_meta": {
        "summary": "a scratch kernel's archive flag and tags",
        "request": {
            "name": _k("string", "the scratch kernel (or names)"),
            "names": _k("array", "several kernels", items="string"),
            "archived": _k("boolean", "file it under Archive"),
            "tags": _k("array", "replace the tags", items="string"),
        },
        "reply": "ok, kernels {name: {archived, tags, tags_source}}",
    },
    "project_meta": {
        "summary": "set a project's category and archive flag",
        "request": {
            "id": _ID,
            "category": _k("string", "the picker heading"),
            "archived": _k("boolean", "file it under Archive"),
        },
        "reply": "ok, id, category, archived, updated_ns",
    },
    "project_delete": {
        "summary": "delete a project document (its kernels stay)",
        "request": {
            "id": _ID,
            "dry_run": _k("boolean", "list what would go",
                          default=False),
            "expect_doc_sha256": _k("string", "the dry run's doc_sha256"),
            "expect_updated_ns": _k("integer|string", "the dry run's updated_ns"),
        },
        "reply": "ok, id, deleted; dry_run: would_delete {doc_sha256, "
                 "updated_ns, document, index, targets [{id, artifact_name, "
                 "built, fingerprint}], kept {artifacts, plans}}",
    },
    # -- build ----------------------------------------------------------------
    "recompile_upgrade": {
        "summary": "finish a phased propose_version build (collect the proof)",
        "request": {"name": _NAME,
                    "upgrade_token": _k("string", "the phase-A token",
                                        required=True),
                    "inline_artifact": _k("boolean", "return the artifact",
                                          default=False),
                    "panes_if_changed": _PANES_IF_CHANGED,
                    "inline_slice": _INLINE_SLICE},
    },
    "split_refine": {
        "summary": "the background search for a finer split of a build that kept statements whole",
        "request": {"name": _NAME},
        "reply": "ok, name, state (none, running, ready, exact, stopped, failed), running, before, "
                 "whole, reason; on ready a recompile publishes the finer split",
    },
    "compile_advisor": {
        "summary": "where compile time goes (nvcc time trace)",
        "request": {"name": _NAME,
                    "trace": _k("boolean", "the device-time trace inline; false: "
                                "trace_path, trace_bytes", default=True)},
    },
    "import_binary": {
        "summary": "import a DSL cubin bundle as imp__<subject>; no compile",
        "request": {
            "bundle_b64": _k("string", "bundle tar.gz, base64 (<= 6 MB)"),
            "upload": _k("string", "chunked upload id"),
            "seq": _k("integer", "chunk index"),
            "data_b64": _k("string", "chunk bytes, base64"),
            "last": _k("boolean", "final chunk", default=False),
            "commit": _k("boolean", "import the uploaded chunks"),
            "path": _k("string", "bundle dir or .tar.gz under an import root"),
            "subject": _k("string", "the bundle's subject (lane hint)"),
        },
    },
    "import_launch": {
        "summary": "store a captured launch of an imported kernel",
        "request": {
            "subject": _k("string", "the import's subject", required=True),
            "launch": _k("object", "import-launch@1 record", required=True),
            "files": _k("object", "launch/<n>.bin: base64"),
        },
    },
    "load_export": {
        "summary": "a verified SASS edit of an imported kernel, as a load entry for its own program",
        "request": {"name": _k("string", "an imported kernel's name", required=True),
                    "patch_id": _k("integer", "absent: the active patch")},
    },
    "launch_spec": {
        "summary": "the remembered launch and build record",
        "request": {"name": _NAME,
                    "function": _k("string", "the kernel (with launch)"),
                    "launch": _k("object", "{grid, block, shmem, dims, gpu_type}"),
                    "build": _k("object", "{nvcc_policy, extra_flags, unroll, unroll1, compiler: auto|nvcc|nvrtc, cuda: X.Y}",
                                note="cuda is the first compile's CUDA release, 13.0 to 13.5 (status cuda_releases "
                                     "says which are installed); auto only on the pinned one; null clears it"),
                    "clear": _k("boolean", "reset the record",
                                default=False),
                    "source_hints": _k("boolean", "include the source kernel names and dynamic shared memory hints",
                                       default=True),
                    "seed": _k("boolean", "store only unset fields",
                               default=False)},
    },
    # -- run, measure, verify ---------------------------------------------------
    "profile_diff": {
        "summary": "diff two stored NCU profiles",
        "request": {"name": _k("string", "the artifact",
                               required=True),
                    "run_id": _k("string", "the profile (default: newest)"),
                    "ref_run_id": _k("string", "the other side"),
                    "vs": _k("string", "the previous comparable", enum=["previous"])},
    },
    "sass_capture": {
        "summary": "capture a version's SASS values for compare",
        "request": {"version": _k("string", "the version", required=True),
                    "kernel": _k("string", "the function"),
                    **_DIMS3,
                    "max_slots": _k("integer", "vtrace slots, 1..4096", default=512),
                    "classes": _k("array", "gpr, ur, pred, none",
                                  items="string"),
                    "gpu_type": _s("string")},
    },
    "numscope_diff": {
        "summary": "Compare saved outputs. Check report.meta.partial_outputs for samples.",
        "request": {"diff_h5": _k("string", "run h5_path or KernelBox dump_diff .h5"),
                    "candidate": _k("string", ".npz, .npy, or .h5 with tensors/"),
                    "reference": _k("string", "same formats as candidate")},
        "reply": "report contains summary metrics and html_file links to the interactive report when kept. "
                 "Use paths from h5_list or the run.",
    },
    "crossval": {
        "summary": "prove the CUDA trace against the SASS vtrace",
        "request": {"name": _NAME,
                    "kernel": _k("string", "the __global__ to check"),
                    "function": _k("string", "alias of kernel"),
                    "arch": _k("string", "compile arch (agrees with gpu_type)"),
                    "gpu_type": _s("string"),
                    "include_wave": _k("boolean", "also store the vtrace",
                                       default=False),
                    **_DIMS3},
    },
    "crossval_rw": {
        "summary": "prove the register R/W model against sass_rw",
        "request": {"name": _NAME},
    },
    "crossval_asm": {
        "summary": "prove the assembler reproduces ptxas's bytes",
        "request": {"name": _NAME},
    },
    "compare": {
        "summary": "compare two versions (comparison@1)",
        "request": {"a": _k("string", "reference: a name, current:<name>, v_… or patch:", required=True),
                    "b": _k("string", "candidate: the same forms", required=True),
                    "trace_a": _k("string|boolean", "A's CUDA trace: auto, none or an id", default="auto"),
                    "trace_b": _k("string|boolean", "B's CUDA trace (as trace_a)",
                                  default="auto"),
                    "sass_trace_a": _k("string|boolean", "A's SASS trace: auto, none or an id", default="auto"),
                    "sass_trace_b": _k("string|boolean", "B's SASS trace (as "
                                                         "sass_trace_a)", default="auto"),
                    "format": _k("string", "add the aligned rows: text or json",
                                 enum=["text", "json"]),
                    "changed_only": _k("boolean", "rows whose SASS or values changed",
                                       default=True),
                    "limit": _k("integer", "rows on this page", default=64)},
        "next": "comparison_get {comparison, offset} pages the rows",
    },
    "comparison_get": {
        "summary": "a stored comparison's aligned SASS rows and values, paged",
        "request": {"comparison": _k("string", "comparison_id (cmp_…) or file", required=True),
                    "offset": _k("integer", "first row", default=0),
                    "limit": _k("integer", "rows per page", default=64),
                    "changed_only": _k("boolean", "rows whose SASS or values changed",
                                       default=True),
                    "format": _k("string", "rows as", enum=["text", "json"],
                                 default="text"),
                    "series": _k("boolean", "list the value series (correlate's)",
                                 default=False)},
    },
    "trace_list": {
        "summary": "stored CUDA value traces and diffs, newest first",
        "request": {"name": _k("string", "the artifact"), "function": _FUNCTION_FILTER,
                    "kind": _k("string", "what to list", enum=["trace", "diff", "all"],
                               default="trace"),
                    "limit": _k("integer", "rows", default=50),
                    "offset": _k("integer", "first row", default=0),
                    "format": _k("string", "TSV text or objects", enum=["text", "json"],
                                 default="text")},
    },
    "trace_get": {
        "summary": "a stored CUDA trace: its verdict and a waveform page",
        "request": {"id": _k("string", "a trace id (tr_…)"),
                    "name": _NAME_OR_RUN, "function": _FUNCTION_FILTER,
                    "warp": _k("integer", "the warp (default: the first)"),
                    "lanes": _k("string|array", "lanes, \"0-7,16\""),
                    "lines": _k("string|array", "source lines"),
                    "parts": _k("string|array", "sub-expression ids"),
                    "iter": _k("string|array", "iterations"),
                    "side": _k("string", "a block trace's path", enum=["sass", "ref"]),
                    "offset": _k("integer", "first instance", default=0),
                    "limit": _k("integer", "instances per page", default=64),
                    "format": _k("string", "matrix text, objects or per-lane records",
                                 enum=["matrix", "json", "threads"], default="matrix")},
    },
    "trace_diff": {
        "summary": "diff two stored CUDA traces (stores a tdiff@1)",
        "request": {"a": _k("string", "reference trace id", required=True),
                    "b": _k("string", "trace under test", required=True),
                    "threads": _k("integer", "per-thread lines in the text", default=16),
                    "store": _k("boolean", "write the tdiff@1 into the catalog (false: answer only)",
                                default=True)},
    },
    "trace_explain": {
        "summary": "why a stored CUDA trace hangs, NaNs or diverges",
        "request": {"id": _k("string", "the trace (tr_…)"),
                    "name": _NAME_OR_RUN, "function": _FUNCTION_FILTER,
                    "against": _k("string", "a reference trace id"),
                    "sources": _k("boolean", "append the source listings", default=True)},
    },
    "import_ir": {
        "summary": "an imported kernel's IR stages, or one stage's lines",
        "request": {"name": _NAME, "stage": _k("string", "an IR stage (absent: the list)"),
                    "version": _k("string", "a version id"),
                    "lines": _k("string", "\"lo-hi\", 1-based"),
                    "at": _k("string|integer", "the IR of a Python line, file.py:42")},
    },
    "correlate": {
        "summary": "rank a comparison's series against an anchor",
        "request": {"comparison": _k("string", "its mindex file or comparison_id",
                                     required=True),
                    "anchor": _k("object", "{side: a|b, series: int}", required=True),
                    "top_k": _k("integer", "candidates returned, 1..128", default=32),
                    "min_common": _k("integer", "fewest shared cells", default=3),
                    "raw_interpretation": _k("string", "how raw bits decode",
                                             enum=list(_RAW_INTERPRETATIONS),
                                             default="auto"),
                    "include_self": _k("boolean", "keep the anchor as a candidate",
                                       default=False),
                    "candidates": _k("array", "[{side, series}]; overrides against",
                                     items="object"),
                    "against": _k("string", "whose series are candidates",
                                  enum=["a", "b", "both"], default="both")},
    },
    "bench_ledger": {
        "summary": "the artifact's benchmark history: per-GPU baseline, best "
                   "and the noise verdict",
        "request": {"name": _NAME,
                    "function": _k("string", "only this kernel's rows"),
                    "limit": _k("integer", "the newest rows, 1..1000", default=1000),
                    "gpu_type": _k("string", "only this GPU label's rows"),
                    "gpu": _k("string", "only this device: a uuid prefix or a "
                                        "model substring"),
                    "since": _k("number|string", "rows from: epoch s or ISO date"),
                    "side": _k("string", "only this side",
                               enum=["original", "patched", "ref"]),
                    "format": _k("string", "row objects or TSV text",
                                 enum=["json", "text"], default="json"),
                    "vs": _k("array", "[a, b] run ids: b's time vs a's, any kernels",
                             items="string"),
                    "pair": _k("string", "a bench_pair run id: its stored call")},
        "reply": "ok, total, count, gpu, baseline, best, fastest, best_vs_baseline "
                 "{call, delta_pct, noise_pct}, per_gpu [...], entries (json) or "
                 "text (a legend, one summary line a GPU, one TSV line a row)",
    },
    "ref_compare": {
        "summary": "current vs the pin (none: this source's reference) in one call: outputs, "
                   "perf verdict, SASS diff, values; two kernels: bench_pair",
        "request": {"name": _NAME,
                    "ref": _RUN_EXTRA["ref"],
                    "expected": _s("boolean", default=True),
                    "input_checks": _s("object"),
                    "function": _SUBJECT["function"],
                    **LAUNCH_KEYS,
                    "dims": _RUN_EXTRA["dims"],
                    "cooperative": _RUN_EXTRA["cooperative"],
                    "bench": _k("boolean|object", "the timing (default "
                                "{benchtime: 0.3, warmup: 5}); false: none",
                                note="the timing is one bench_pair (a: the pin, b: the "
                                     "current build, outputs same); false, numscope: true, "
                                     "a readback pick and remember: true take the run "
                                     "compare (run {ref, compare}) instead"),
                    "phased_timing": _RUN_EXTRA["phased_timing"],
                    "numscope": _RUN_EXTRA["numscope"],
                    "remember": _RUN_EXTRA["remember"],
                    "readback_elements": _RUN_EXTRA["readback_elements"],
                    "readback_storage": _RUN_EXTRA["readback_storage"],
                    "sol": _k("object", "{bytes, flops, peak, gbps}: perf.sol"),
                    "ref_launch": _k("object", "{grid, block, shmem}: the ref's own launch",
                                     note="side a's own keys in the pair, cluster from its "
                                          "own cubin; every other launch key is both sides'"),
                    "sass": _k("boolean", "the SASS diff lens", default=True),
                    "values": _k("boolean", "the value-trace lens", default=True)},
        "reply": "ok, run_id (the stored pair, or compare), ref {version_id}, outputs {state, "
                 "n, differ, worst, sampled, sides {ref, current}, verdict {pass, tier, "
                 "reasons, evaluated}}, perf {path (bench_pair or run_compare), path_why, "
                 "call, delta_pct, noise_pct, ref_median_us, cur_median_us, why_code, why, "
                 "rounds, caveat}, sass {state, changed, added, removed, renamed_only, encoding_only}, "
                 "values {series_compared, series_diverged}, readback_storage (the run "
                 "compare's, as run's reply says it), gpu, text",
        "next": "run_id: runs; a pair's: bench_ledger {name, pair: run_id}; sass_diff {a, b} "
                "for the hunks",
    },
    "sweep": {
        "summary": "every point of the plan's [sweep] (grammar: help plans), one "
                   "dispatch: verdict per point, aggregate; reference compares every row with one",
        "request": {"name": _NAME,
                    "function": _k("string", "the kernel; give this or functions"),
                    "functions": _k("array", "several kernels of the artifact's one build, "
                                             "each at its own plan's points", items="string"),
                    "reference": _k("object", "{function?, point?}: the row each row's "
                                              "vs_ref compares with; default the first "
                                              "kernel's default"),
                    "patch_id": _SUBJECT["patch_id"],
                    "plan": LAUNCH_KEYS["plan"],
                    "points": _k("array", "a subset, by name (with functions: of each "
                                          "kernel's points)", items="string"),
                    "compare": _k("boolean", "vs ref, else the original: outputs must agree "
                                 "(and [expected]); a score needs all points passing"),
                    "ref": _s("string"),
                    "bench": _k("boolean|object", "as run's"),
                    "repeat": _k("boolean|integer", "as run's: every swept point's determinism "
                                                    "check; the reference side never repeats"),
                    "gpu_type": _s("string"),
                    "timeout": _k("number", "per-launch seconds, 0.05..60 (default 5), not the "
                                            "whole sweep"),
                    "limit": _k("integer", "rows kept"),
                    "placement_wait_s": _s("number"),
                    "sol": _k("object", "run's sol; bytes or flops may be a dims expression "
                                        "(\"12*n\"); rows: bytes, gbps, roof_pct if a roof")},
        "reply": "ok, sweep_id, aggregate {state, points, pass, fail, refused, "
                 "error, unverified, worst, score {geomean_speedup, worst} | null, score_why}, "
                 "axes [{key: function | dims.<d>, values}], reference? {function, point, "
                 "time_us, state}, gpus (8-hex board uuids), rows [{point, function, at, "
                 "state, time_us, gpu, vs_ref? {speedup, outputs: same | differ | "
                 "not_compared, same_board, why}, speedup?, judged_by?, bytes?, gbps?, "
                 "roof_pct?}], dispatches, "
                 "gpu_held_ms (dispatch wall time after KernelBox admission), queue_ms, "
                 "batch_timing? (whole batches, including timing references, excluding idle), "
                 "elapsed_ms (the whole call, queue included), cubin_sha256, plan, pruned? (a "
                 "count: the oldest stored sweeps this write removed to keep 200 per artifact, "
                 "all its kernels together), pruned_note? (the same in words), prune_error? (why "
                 "the cap could not be kept; the sweep is still stored), stored? and store_note? "
                 "(stored: false and sweep_id null when the record was not saved, such as when "
                 "another sweep held the folder past 5 s; store_note says why, and the rows are "
                 "still the reply's)",
        "next": "sweep_get {name, sweep_id, offset} pages the rows",
    },
    "sweep_get": {
        "summary": "a stored sweep's rows, paged",
        "request": {"name": _NAME,
                    "sweep_id": _k("string", "sw_…", required=True),
                    "offset": _k("integer", "first row"),
                    "limit": _k("integer", "rows"),
                    "reference": _k("object", "{sweep_id?, function?, point?}: judge each row "
                                              "against that row (of sweep_id if given), no GPU "
                                              "run")},
    },
    "sweep_list": {
        "summary": "an artifact's stored sweeps, newest first, without their rows (an artifact "
                   "keeps its newest 200, all its kernels together)",
        "request": {"name": _NAME,
                    "function": _k("string", "only the sweeps that ran this kernel"),
                    "limit": _k("integer", "sweeps, 1..50 (default 20)"),
                    "before": _k("string", "sw_…: the page after this sweep, the reply's next")},
        "reply": "ok, name, sweeps [{sweep_id, t, functions, points (a count), rows_total, plan "
                 "{name, hash8}, patch_id, cubin_sha256, version_id, gpu_type, dispatches, "
                 "aggregate, compare?, reference {function, point, time_us} | null, axes (their "
                 "keys), judgeable, why?} or {sweep_id, t: null, unreadable: true}], next (a "
                 "sweep_id for before, or null; a function filter parses at most max(50, "
                 "limit x 3) records and its next says where it stopped), cap (200), count, "
                 "at_cap, over_cap (a folder from before the cap holds more, and keeps them), "
                 "capped (the cap manages the folder: its .cap200 mark is valid), prunes "
                 "(the next sweep removes the oldest record: a capped folder at 200 or more, or "
                 "an unmarked one at exactly 200); a "
                 "folder that cannot be read refuses 503 sweeps_unreadable",
        "next": "sweep_get {name, sweep_id} opens one, and with reference: {sweep_id} judges "
                "another sweep against it",
    },
    "sweep_plan_edit": {
        "summary": "show, or with save write, an edit of a kernel's [sweep] points, product and max_points in its "
                   "plan file or its #plan block (a block's save rebuilds once)",
        "request": {"name": _NAME,
                    "function": _k("string", "the kernel whose sweep this is", required=True),
                    "plan": LAUNCH_KEYS["plan"],
                    "sweep": _k("object", "{points?, product?, max_points?}: absent stays, null removes; "
                                          "product: {axis: [values] | null}"),
                    "save": _k("boolean", "write the edit; without it nothing changes", default=False),
                    "base_sha256": _k("string", "the preview's base_sha256, required with save: a text "
                                                "that moved since refuses plan_changed"),
                    "version_id": _k("string", "the preview's version_id (a block's save): a build since "
                                               "refuses subject_moved"),
                    "inline_artifact": _k("boolean", "with a save that rebuilds, return the artifact",
                                          default=False)},
        "reply": "ok, stage (preview | done), where (file | infile), where_words, base_sha256 (of the "
                 "whole text read: the plan file, or the .cu), version_id (infile), sweep_before, "
                 "sweep_after, changed, diff [{kind same | del | add, old, new, text}] (2 lines of "
                 "context, the file's own line numbers), lines_moved {after_line, by} | null, "
                 "also_applies_to, overridden_by_file (infile), block_sweep? (file, when the "
                 "kernel's block also sets the sweep); a save adds saved, and eval and broken (file) "
                 "or the build's reply (infile); a save of the source that fails after its build began "
                 "says disk_holds (before | edit | other) with source_on_disk; a refusal before "
                 "that says nothing was written; refusals plan_changed, unbuilt_source, "
                 "sweep_edit_mismatch, sweep_edit_<why>",
        "next": "sweep {name, function} runs the new points",
    },
    "ref_set": {
        "summary": "pin, read or clear the kernel's reference",
        "request": {"name": _NAME,
                    "version": _k("string", "pin current, stated, v_… or patch:…; absent = read"),
                    "function": _k("string", "with version: ref function symbol/name; absent = same"),
                    "clear": _k("boolean", "unpin", default=False)},
    },
    "ref_config": {
        "summary": "read, store or clear the acceptance predicate",
        "request": {"name": _NAME,
                    "acceptance": _k("object", "the predicate to store; absent = read"),
                    "clear": _k("boolean", "remove it", default=False)},
    },
    "sass_diff": {
        "summary": "SASS diff of two versions, per function",
        "reply": "summary, functions (hunks), resources (registers, stack_bytes, local_bytes, "
                 "ldl, stl and lines that moved, b minus a)",
        "request": {"a": _k("string", "side a: a name (its current build), v_<24 hex> (a version_id) "
                                 "or patch:<name>:p<n>", required=True),
                    "b": _k("string", "side b, the same forms", required=True),
                    "function": _k("string", "same symbol or unique source name on both sides (default all)")},
    },
    # -- SASS edit ----------------------------------------------------------------
    "patch_history": {
        "summary": "undo, redo or activate a SASS patch",
        "request": {"name": _NAME,
                    "op": _k("string", "the move", enum=["undo", "redo", "activate"],
                             required=True),
                    "child": _k("integer", "redo: which direct child"),
                    "patch_id": _k("integer", "activate: the node (0 = the original)"),
                    "via": _k("string", "an undo-list move", enum=["undo", "redo"]),
                    "expect": _k("object", "the working state shown")},
    },
    "sass_textedit": {
        "summary": "edit SASS when ptxas will not emit the code you want: dump a function as "
                   "text, check, apply as a patch (first read help {topic: \"sass\"})",
        "request": {"name": _NAME,
                    "function": _k("string", "the SASS kernel symbol, or a function inside a linked kernel",
                                   required=True,
                                   note="A whole-program build keeps each __noinline__ component inside its "
                                        "kernel's text. Name one by its symbol (with or without the "
                                        "$<kernel>$ prefix) or its source name: dump_only then returns its "
                                        "rows alone, rows count from its first row, and the reply's scope "
                                        "names it. An apply of its rows, or a check_only that sends them "
                                        "as text, works on that function alone, in place, and refuses "
                                        "function_in_kernel for now when it carries a vsass or an "
                                        "import_format that is not empty, false, zero or null, as does "
                                        "such a check of text whose allocation needs a register count "
                                        "its kernel does not declare (#5097, #5283)."),
                    "dump_only": _k("boolean", "return the text, write nothing; with a patch active "
                                    "above the base, that patch, read only", default=False,
                                    note="The reply's state names the node and its cubin sha256. "
                                         "base: true dumps the edit base and its base_sha256."),
                    "base": _k("boolean", "dump_only: the edit base and its base_sha256, even "
                                          "with a patch active"),
                    "read_only": _k("boolean", "dump_only: the listing as is, even an "
                                    "inline build's twin; no base_sha256"),
                    "rows": _k("array", "dump_only: [lo, hi] rows by idx (0-based, hi exclusive), "
                                        "as text, read only", items="integer",
                               note="idx as sass_pipe counts: the dump's nth [0xPC] row is idx n. "
                                    "The same format, with ctrl.spans and columns cut to the "
                                    "window; the reply's window names the rows and their PCs. "
                                    "A bad window refuses bad_rows."),
                    "ctrl": _k("object", "{spans: bool, mode: auto|pins|manual}"),
                    "columns": _k("array", "dump_only: [\"live\", \"bif\"]: a TSV by [0xPC] (live regs, "
                                           "B in flight)", items="string"),
                    "text": _k("string", "the WHOLE function, edited: a [0xPC] row left out is "
                                         "deleted, [NEW] adds one",
                               note="Send the base dump's whole text back with your changes. Rows "
                                    "may move, and virtual registers are allowed (help topic vsass)."),
                    "edits": _k("array", "targeted hunks: [{row, replace}, {row, ctrl}, {after, insert}, {delete}]",
                                items="object",
                                note="Alternative to 'text': applies hunks to base dump (sets ctrl "
                                     "pins+spans automatically if spans/ctrl present) and echoes hunk_diff."),
                    "base_sha256": _k("string", "the dump's stamp (409 if moved)"),
                    "check_only": _k("boolean", "a full apply's verdicts, as slow; write nothing",
                                     default=False),
                    "import_format": _k("string", "listing: a pasted nvdisasm listing",
                                        enum=["listing", "hsass"]),
                    "vsass": _k("object", "virtual registers: {on_pressure: strict|grow|fail|rename, "
                                          "precise, dry_run, block_threads}"),
                    "sched": _k("string", _EDIT_SCHED_DOC, note=_EDIT_SCHED_NOTE),
                    "run": _k("object", _RUN_BAG, keys="textedit:_RUN_VOCAB"),
                    "sched_presets": _k("boolean", "with cubin_sha256 alone: which presets' floor "
                                                   "checks flag each row of that applied patch",
                                        note="Ask after an apply whose sched_verify flags a row; an "
                                             "apply checks its own preset only. Reply: rows "
                                             "[{idx, presets}], presets_unchecked, presets_ms."),
                    "cubin_sha256": _k("string", "sched_presets: the apply reply's cubin_sha256"),
                    "force_words": _k("boolean", "keep the exact SASS controls in an unverified trial",
                                      note="Keep every [0xPC] in place. A RAW=0x row supplies all 32 hex digits. "
                                           "Omit run, sched, sched_force, pins and previews. Requires nvdisasm. "
                                           "Inspect forced_rows and unverified_schedule before deciding to run."),
                    "sched_force": _k("boolean", "an apply: write its floor and scoreboard findings anyway, "
                                                 "marked unverified",
                                      note="This apply only, never stored. When it wrote a finding, the reply "
                                           "says sched_forced and verified: false, and the patch, its version "
                                           "and its runs carry unverified_schedule. Every other refusal stands.")},
    },
    "sass_lint": {
        "summary": "assembly verdicts for changed SASS rows",
        "request": {"name": _NAME,
                    "function": _k("string", "echoed back"),
                    "lines": _k("array", "[{n, text}], at most 512", required=True,
                                items="object"),
                    "base_sha256": _k("string", "the dump's stamp")},
    },
    "inline_sass": {
        "summary": "patch the source's __sass__ blocks (SASS in the .cu, which a build patches "
                   "itself) into the cubin again (first read help {topic: \"sass\"})",
        "request": {"name": _NAME,
                    "function": _k("string", "only this kernel (needed with run)"),
                    "mode": _k("string", " or ".join(_IS_MODES) + "; absent: the serve's sched_default",
                               note="Old names work (exact_safe is nvidia_mimicry). A block's own "
                                    "sched(...) beats it, and only a block names a lowering (hardware, "
                                    "nvidia_mimicry+rows: aggressive, tighter than NVIDIA; help inline_sass). "
                                    "The reply's sched.preset and sched.source say what ran and where it came "
                                    "from; when the scheduler reports pairs spaced tighter, the reply carries sched.aggressive."),
                    "dry_run": _k("boolean", "stop after bind; write nothing",
                                  default=False),
                    "verify": _k("string", "when the oracle gate runs",
                                 enum=list(_IS_VERIFY)),
                    "sb_scope": _k("string", "whose control words may change",
                                   enum=list(_IS_SB_SCOPES), default=_IS_SB_SCOPES[0]),
                    "on_pressure": _k("string", "a block over the register count",
                                      enum=list(_IS_PRESSURE), default=_IS_PRESSURE[0]),
                    "pred_live_out": _k("string", "a live-out marker predicate",
                                        enum=list(_IS_PRED_LIVE_OUT),
                                        default=_IS_PRED_LIVE_OUT[0]),
                    "force": _k("boolean|string", "build past a refusal that leaves a runnable cubin, marked unverified"),
                    "spans": _k("boolean", "echo each block's rows with their shipped control spans"),
                    "pin_words": _s("boolean|string"),
                    "run": _k("object", _RUN_BAG, keys="textedit:_RUN_VOCAB"),
                    "expect": _k("object", "the working state it patches, a reply's working as it is; "
                                 "required unless dry_run",
                                 note="Send the `working` that state {name} returns, or that the last write's "
                                      "reply (a build, propose_version, kernel_new, a patch) carries for the "
                                      "state it left. While a build waits for its proof it names that build, "
                                      "which the serve lands first. A state that moved refuses 409 "
                                      "expect_mismatch, and nothing is patched or landed.")},
        "reply": "ok, stage, instances, sched, regcount, warnings; dry_run (a bind/engine refusal too): atlas "
                 "{available, rows, exact, lines [{block, line, text, verdict, head, use?, "
                 "differs?}] (non-exact rows only, <= 32; more), unjudged?} or {available: "
                 "false, why}: the ISA atlas's reading of each __sass__ row, the editor's "
                 "hover, hint and Use <head> fix; pin_words: pinned_words, inline_sass_words' pin reply "
                 "for the applied build ({error} when it cannot be read)",
    },
    "inline_sass_ref": {
        "summary": "rebuild the source's reference (pins nothing)",
        "request": {"name": _NAME,
                    "inspect": _k("boolean", "eligibility only; build nothing",
                                  default=False)},
    },
    "inline_sass_words": {
        "summary": "pin or strip control spans on __sass__ rows (returns source + diff, writes nothing)",
        "request": {"name": _NAME,
                    "action": _k("string", "pin writes shipped words; strip removes spans",
                                 required=True, enum=["pin", "strip"]),
                    "line": _k("integer", "block line (default: all blocks)"),
                    "source": _k("string", "source text (default: active build's); a pin needs the "
                                           "build's own text"),
                    "single_instance_only": _s("boolean", default=False),
                    "mode": _s("string", enum=["full", "stalls_only", "scoreboards_only"])},
        "reply": "ok, action, source, diff, changed, blocks, pads; pin: pinned, unchanged, skipped [{line, why}], "
                 "block_instances; strip: stripped",
    },
    "kbox_reschedule": {
        "summary": "optimize SASS on sm_100a, sm_103a or sm_120a",
        "request": {"name": _NAME,
                    "function": _k("string", "the SASS function"),
                    "rename": _k("boolean", "rename registers", default=True),
                    "force": _k("boolean", "apply without a modelled gain",
                                default=False),
                    "regcount": _k("integer", "registers per thread, 1..255"),
                    "effort": _k("string", "obvious, fast, balanced or thorough. Omit for hardware", default="balanced"),
                    "categories": _k("array", "latency, banks, scoreboards, coalesce",
                                     items="string", note="Only for obvious mode. Latency and banks are on by default. "
                                     "Scoreboards can delay one wait. Coalescing requires a whole kernel. "
                                     "The fallback keeps scalar loads if any lane is misaligned."),
                    "max_threads": _k("integer", "legacy block size cap, 1..1024, incompatible with regcount"),
                    "region": _k("array", "[lo, hi] instruction indices",
                                 items="integer"),
                    "sched": _k("string", _RESCHED_SCHED_DOC, note=_RESCHED_SCHED_NOTE +
                                " Hardware needs the whole kernel. Its output carries the below_contract label."),
                    "features": _k("object", _FEATURES_DOC, note=_FEATURES_NOTE)},
    },
    "inline_sass_optimize": {
        "summary": "optimize one __sass__ block's order and registers on the whole shipped SASS; returns its new "
                   "source and diff (sm_100a, sm_103a, sm_120a)",
        "request": {"name": _NAME,
                    "line": _k("integer", "a line of the block", required=True),
                    "features": _k("object", _FEATURES_DOC, note=_FEATURES_NOTE),
                    "force": _k("boolean", "answer the plan without a modelled gain", default=False),
                    "max_threads": _k("integer", "the largest blockDim, 1..1024"),
                    "sched": _k("string", "Choose " + ", ".join(_IS_MODES) + ".", note=_RESCHED_SCHED_NOTE),
                    "source": _k("string", "the editor's text, which must be the active build's")},
        "reply": "ok, applied, changed, source (the whole new text), diff, moved, renamed, features (as they ran), "
                 "notes, region, function, model_makespan, static_stall_sum_before; reason when not applied",
    },
    "latency_recompute": {
        "summary": "recompute the latency model of a cubin",
        "request": {"name": _NAME,
                    "function": _s("string", required=True),
                    "sections": _k("array|string", "optional sections: "
                                                   + ", ".join(_LAT_SECTIONS),
                                   items="string"),
                    "arch": _k("string", "the tables' arch"),
                    "gpu_type": _k("string", "picks the arch if nothing else does"),
                    "patch_id": _k("integer", "a retained patch (0 = original)"),
                    "capture_file": _k("string", "a capture's kept cubin (its cubin_file)")},
    },
    # -- launch plans ---------------------------------------------------------------
    "plan_generate": {
        "summary": "generate the default launch plan",
        "request": {**_PLAN_SUBJECT,
                    "format": _k("string", "the language",
                                 enum=["toml", "python"]),
                    "comments": _k("boolean", "annotated or terse", default=False),
                    "write": _k("boolean", "save and evaluate it", default=False),
                    "launch": _k("string", "import: the stored launch to "
                                 "replay (default the newest)"),
                    **_PLAN_NAME},
    },
    "plan_eval": {
        "summary": "evaluate the launch plan",
        "request": {**_PLAN_SUBJECT,
                    "source": _k("string", "plan text to save first"),
                    "format": _k("string", "the save format",
                                 enum=["toml", "python"]),
                    "shape": _s("string"),
                    **_PLAN_NAME},
    },
    "plan_trust": {
        "summary": "grant a python plan local evaluation (humans)",
        "request": {**_PLAN_SUBJECT, **_PLAN_NAME},
    },
    "plan_convert": {
        "summary": "convert the launch plan to the other format",
        "request": {**_PLAN_SUBJECT,
                    "to": _k("string", "the format to convert into",
                             enum=["toml", "python"], required=True),
                    "write": _k("boolean", "save and evaluate it",
                                default=False),
                    **_PLAN_NAME},
    },
    "plan_header": {
        "summary": "read or save a python plan's header module",
        "request": {"name": _k("string", "the plan's artifact"),
                    "function": _k("string", "the plan's kernel"),
                    "project": _PLAN_SUBJECT["project"], "target": _PLAN_SUBJECT["target"],
                    "header": _k("string", "the header (needed without a plan)"),
                    "source": _k("string", "header text to save; absent = read"),
                    "scope": _k("string", "the plan's copy or the shared store",
                                enum=["local", "shared"])},
    },
    "plan_header_clone": {
        "summary": "copy the shared header into the plan",
        "request": {**_PLAN_SUBJECT,
                    "header": _k("string", "the header (must be the plan's)")},
    },
    # -- H5 explorer (hermetic; paths sit under the data dir, the workdir or a
    # -- KSCOPE_H5_ROOTS root) ----------------------------------------------------------
    "h5_list": {
        "summary": "list the .h5/.pt files; scoped: runs named, saved copies",
        "request": {"root": _k("string", "one allowed root only")},
    },
    "h5_meta": {
        "summary": "a .h5/.pt file's datasets, or a suite's cases",
        "request": {"path": _k("string", "a file (a run's: its reply's h5_path) or suite "
                                         "directory", required=True),
                    "fetch": _k("boolean", "false: page nothing home",
                                default=True)},
    },
    "h5_slice": {
        "summary": "a bounded slice of one dataset",
        "request": {"path": _H5_PATH, "dataset": _H5_DATASET,
                    "offset": _k("integer", "the first flat element", default=0),
                    "count": _k("integer", "elements, max 65536", default=256),
                    "stride": _k("integer", "step between elements", default=1),
                    "shape": _k("array", "[rows, cols] view (stride 1)",
                                items="integer"),
                    "col_count": _k("integer", "with shape: each row's first columns only, so more rows fit"),
                    "exact": _k("boolean", "values as exact decimal strings", default=False)},
    },
    "h5_stats": {
        "summary": "statistics and a histogram of one dataset",
        "request": {"path": _H5_PATH, "dataset": _H5_DATASET,
                    "bins": _k("integer", "histogram bins, 2..1024", default=64)},
    },
    "put_artifact": {
        "summary": "stage one dataset on KernelBox once; a run binds its handle: "
                   "input.per_buffer {<buffer>: {artifact: <handle>}}",
        "request": {"h5": _k("string", "the .h5 file (a run's: its reply's h5_path)", required=True),
                    "dataset": _H5_DATASET,
                    "elem": _k("string", "the buffer's element type (default: the dataset's)")},
        "next": "run {..., input: {per_buffer: {<buffer>: {artifact: <handle>}}}}. The bytes go up once, in "
                "256 MiB shards the worker sha256-checks. KernelBox keeps them for this client alone and "
                "evicts an artifact whole: past 1 GiB of the client's artifacts (its oldest go first), 72 h "
                "after its last run, or under the store's 2 GiB limit, every client's blobs together, oldest "
                "first; never while a run that names it is queued or running. A run zero-pads a buffer longer "
                "than the artifact and refuses a shorter one or another element type. A serve that keeps "
                "nothing remote, a storeless KernelBox and a person-tier token refuse it.",
    },
    "h5_diff": {
        "summary": "element-wise difference of two datasets",
        "request": {"path_a": _k("string", "side A's file", required=True),
                    "dataset_a": _k("string", "side A's dataset", required=True),
                    "path_b": _k("string", "side B's file (default: path_a)"),
                    "dataset_b": _k("string", "side B's dataset (default: dataset_a)"),
                    **_TOL,
                    "reference": _k("string", "side whose magnitude scales rtol and relative error",
                                    default="b", enum=["a", "b"]),
                    "worst_k": _k("integer", "worst elements, 0..256", default=16)},
    },
    "h5_accuracy": {
        "summary": "accuracy of a dataset against a reference (KernelBox outputs: "
                   "run_cubin's numscope)",
        "request": {"path_a": _k("string", "the reference file", required=True),
                    "dataset_a": _k("string", "the reference dataset", required=True),
                    "path_b": _k("string", "the candidate file (default: path_a)"),
                    "dataset_b": _k("string", "the candidate dataset"),
                    "path_x": _k("string", "the scatter x input's file"),
                    "dataset_x": _k("string", "the scatter x input"),
                    "max_points": _k("integer", "scatter points, 16..8192", default=2000),
                    "heat_rows": _k("integer", "heatmap rows, 8..256", default=96),
                    "heat_cols": _k("integer", "heatmap columns, 8..512", default=160),
                    "shape": _k("array", "[rows, cols] view",
                                items="integer")},
    },
    "h5_case_compare": {
        "summary": "compare posted tensors against a suite case",
        "request": {"suite_dir": _k("string", "the suite directory", required=True),
                    "case": _k("string", "a case file name in it", required=True),
                    "actuals": _k("array", "tensors {data_b64, dtype, shape}",
                                  required=True, items="object"),
                    **_TOL,
                    "worst_k": _k("integer", "worst per output, 0..256",
                                  default=16)},
    },
    # -- projects (docs/MULTIFILE_PLAN.md) ---------------------------------------------
    "projects": {
        "summary": "the projects this serve knows",
        "request": {"loading_ok": _k(
            "boolean", "while the catalog loads after start, answer "
            "{loading: true} at once")},
    },
    "guest_build": {
        "summary": "a visitor's compile-only build of one CUDA file, kept nowhere",
        "request": {"source": _k("string", "the file's text, at most 8 MiB; toolkit <...> includes, <stdint.h> and <stddef.h> only",
                                 required=True),
                    "split": _k("string", "quick split, or basic lineinfo", enum=["quick", "off"], required=True),
                    "arch": _k("string", "the arch to compile for, by default the serve's own; inline SASS builds "
                                         "for the serve's own alone",
                               enum=list(_GUEST_ARCHES)),
                    "compiler": _k("string", "the first compile's compiler, as launch_spec build.compiler",
                                   enum=["auto", "nvcc", "nvrtc"]),
                    "cuda": _k("string", "the first compile's CUDA release, as launch_spec build.cuda"),
                    "unroll": _k("string|null", "the forced-unroll mode of this build alone, as launch_spec "
                                                "build.unroll; null or absent compiles the source as written",
                                 enum=["none_all", "none_soft", "full_all", "full_soft", None]),
                    "share": _k("boolean", "when true, save a 7-day public share link of the compiled view "
                                           "(handled by GuestServe.relay when share links are on)"),
                    "label": _k("string", "optional kernel label for a guest share link (matches _NAME_RE)")},
        "reply": "ok, view (artifact_view.view_of of the build), split, split_skipped (null or {why}), stages, "
                 "and optional share ({id, name, expires_at}) when share=true via the guest relay; "
                 "a refusal: ok false, code, error; a compile error: stage compile, code guest_compile, stderr",
    },
    "share_create": {
        "summary": "a 7-day public link to a kernel's latest build: its source, SASS and sub-expression lineinfo",
        "request": {"name": _s("string", required=True),
                    "label": _k("string", "the name the link shows (a project target's own: letters, digits, - and _), by default name")},
        "reply": "ok, id (the page opens it at #share=<id>), name, expires_at (Unix seconds), note",
    },
    "project_load": {
        "summary": "one project document",
        "request": {"id": _ID},
    },
    "project_save": {
        "summary": 'create or replace a project; multi-file: {schema: "lineinfo-split/project@2",'
                   ' name, files: {"a.cu": text}, targets: [{id, main}]}',
        "request": {"project": _k("object", "the document",
                                  required=True),
                    "id": _k("string", "the id to save under"),
                    "expect_updated_ns": _k("integer|string", "0 = create only")},
    },
    "project_build": {
        "summary": "build a project target's kernels",
        "request": {"id": _ID,
                    "target": _TARGET,
                    "files": _k("object", "{relpath: text} merged into the "
                                          "project first"),
                    "base_sha256": _k("object", "{relpath: sha256} edit bases"),
                    "gpu_type": _k("string", "the GPU (picks the arch)"),
                    "arch": _k("string", "compile arch (agrees with gpu_type)"),
                    "inline_artifact": _k("boolean", "return the artifact",
                                          default=False),
                    "phased": _k("boolean", "reply after the compile",
                                 default=False),
                    "need_ptx": _k("boolean", "phased: false skips -ptx", default=True),
                    "verify": _VERIFY,
                    "verify_kernels": _k("array", "prove only these symbols",
                                         items="string"),
                    "preempt": _k("boolean", "stop the running proof", default=False),
                    "nvcc_flags": _k("array", "every target's flags, saved",
                                     items="string"),
                    "fast_function": _FAST_FUNCTION,
                    "fast_sections": _FAST_SECTIONS,
                    "inline_slice": _INLINE_SLICE,
                    "run_follows": _RUN_FOLLOWS},
    },
    "project_build_upgrade": {
        "summary": "finish a phased project build",
        "request": {"id": _ID,
                    "target": _TARGET,
                    "upgrade_token": _k("string", "the phase-A token",
                                        required=True),
                    "inline_artifact": _k("boolean", "return the artifact",
                                          default=False),
                    "panes_if_changed": _PANES_IF_CHANGED,
                    "inline_slice": _INLINE_SLICE},
    },
    "project_entries": {
        "summary": "the kernels of a built project",
        "request": {"id": _ID,
                    "target": _k("string", "narrows the phase gate")},
    },
    "project_run": {
        "summary": "run one project kernel, or a program (a launch chain across "
                   "targets, as main.cu runs them) on the GPU",
        "request": {"id": _ID, "function": dict(_ENTRY, required=False),
                    "program": _k("string", "a program plan's name: the launch chain "
                                  "(plan {project, program, source})"), "target": _TARGET,
                    "arch": _k("string", "the arch to build for"),
                    **{k: v for k, v in LAUNCH_KEYS.items() if k != "stored_launch"},
                    **_RUN_EXTRA,
                    "patch_id": _SUBJECT["patch_id"],
                    "verify": _AUTO_BUILD_VERIFY,
                    "dry_run": _k("boolean|string", "resolve only; no GPU",
                                  default=False)},
    },
    "project_trace": {
        "summary": "CUDA value trace of one project entry",
        "request": {"id": _ID, "function": _ENTRY, "target": _TARGET,
                    "arch": _k("string", "the arch to build for"),
                    "verify": _AUTO_BUILD_VERIFY,
                    **{k: v for k, v in LAUNCH_KEYS.items() if k != "stored_launch"},
                    "dims": _RUN_EXTRA["dims"],
                    "cooperative": _RUN_EXTRA["cooperative"],
                    "warp": _k("integer", "the warp to record, -1 = all", default=0),
                    "warps": _k("object|string", "a set, not with warp: {blocks: [0, 17] | smids: [0, 1], "
                                                 "in_block: [0, 3]} or \"blocks=0 in_block=0\""),
                    "device_iter_cap": _k("integer", "first-K firings kept",
                                          default=25)},
    },
    # -- history and store --------------------------------------------------------------
    "exp_tree": {
        "summary": "the experiment forest",
        "request": {"name": _k("string", "one artifact's forest"),
                    "limit": _k("integer", "newest events, 1..2000", default=400),
                    "select": _k("string", "check out this node"),
                    "compact": _k("boolean", "each node as a few small keys; no refs",
                                  default=False),
                    "max_nodes": _k("integer", "newest nodes kept, 1..2000")},
    },
    "tutorial_offer": {
        "summary": "add the shipped tutorials this state lacks, update unedited old ones "
                   "(never touches yours)",
        "request": {"arch": _k("string", "build arch (default: the serve's)"),
                    "again": _k("boolean", "also ones offered before", default=False),
                    "dry_run": _k("boolean", "change nothing; say what it would do",
                                  default=False),
                    "sources_only": _k("boolean", "seed no recordings, now and in later offers",
                                       default=False),
                    "restore": _k("string", "a tutorial: put back the version an update "
                                            "replaced"),
                    "starting": _k("boolean", "the starting kernels instead", default=False),
                    "only": _k("array", "with starting: just these of them", items="string")},
    },
    "runs": {
        "summary": "stored runs, newest first: one row a run with its verdict and "
                   "bench median",
        "request": {"name": _k("string", "an artifact filter"),
                    "function": _FUNCTION_FILTER,
                    "kind": _k("string", "a kind filter", enum=_RUN_KINDS),
                    "limit": _k("integer", "rows, 1..1000", default=50),
                    "offset": _k("integer", "rows skipped (next_offset)", default=0),
                    "format": _k("string", "TSV lines or row objects",
                                 enum=_RUNS_FORMATS, default="text"),
                    "version_id": _k("string", "runs that measured it"),
                    "run_id": _k("string", "that one run, whole (run, bench)"),
                    "kinds": _k("array", "kinds (as kind takes): each one's newest run, one JSON reply "
                                "(sassrun: plain before ktime-timed)",
                                items="string"),
                    "rows_limit": _k("integer", "kinds: each kind's rows, 1..1000 (version_id: 50); else every version's, each with read"),
                    "history": _k("array", "with name, version_id and kinds: these kinds' newest stored runs "
                                  "of every state", items="string")},
        "reply": "ok, total, offset, count, next_offset (when more), text (a legend, "
                 "then one TSV line a run) or rows [{run_id, kind, created_at, artifact, "
                 "function, patch_id, gpu (the compact catalog label when its board ran, "
                 "otherwise the board's device name), gpu_type? (routing label for reruns; "
                 "pass this as gpu_type, never gpu), device? (the board's own name), "
                 "ok, median_us, base_median_us?, base_side?, "
                 "verdict, seeded? (a tutorial recording), version_id?, stack_version?, "
                 "cubin_sha256?, measured_version_id?, state_match? (with version_id), "
                 "plan_differs? (the launch keys its state's own plan set otherwise)}], "
                 "unmatched (with version_id: stored runs of another or unknown state, "
                 "failed tries left out); with "
                 "run_id: run (its row as stored), bench (a sassrun's bench-ledger "
                 "rows: its timing) and table? (a sassrun's buffer table: each buffer's "
                 "head values and check, as its reply had them), or 404 unknown_run; with kinds: newest {kind: row|null}, "
                 "and with version_id or rows_limit rows {kind: [row]}, with version_id "
                 "unmatched {kind: n}, newest_any {kind: row|null} (any state, this name) and "
                 "history {kind: [row]} for the kinds history names (any state, this name, newest "
                 "first, as many as rows); "
                 "the sassrun the Overview draws (newest, and with version_id rows' first "
                 "and newest_any) carries its table?; with rows_limit and no version_id each of rows' rows "
                 "carries read ({op, run_id, name?}: the call that reads it whole) and leaves out "
                 "cubin_sha256, device, gpu_type, patch_id and the artifact and function that filters names",
        "next": "ktime_report {run_id}; sass_trace_get {run_id}; profile_source {name, run_id}",
    },
    "stage_ledger": {
        "summary": "stage timings: median and last per (op, stage)",
        "request": {"op": _k("string", "only this op's rows"),
                    "name": _k("string", "only this artifact's rows"),
                    "arch": _k("string", "only this arch's rows"),
                    "limit": _k("integer", "newest rows, 0..2000", default=200),
                    "summary": _k("boolean", "the table only", default=False)},
    },
    "store_export": {
        "summary": "the workspace (kernels, their states and runs, projects) as a base64 .kscopepack",
        "request": {},
    },
    "store_import": {
        "summary": "add a .kscopepack's kernels this serve lacks; one it has is skipped",
        "request": {"pack_b64": _k("string", "a base64 .kscopepack", required=True)},
    },
    "checkout": {
        "summary": "Work from here: an earlier state becomes your working copy "
                   "(an agent with a token: its own copy)",
        "request": {"name": _s("string", required=True),
                    "version_id": _k("string", "the state", required=True),
                    "expect": _k("object", "the working state shown: {version, "
                                 "patch_version}; agents may omit"),
                    "via": _k("string", "undo|redo: frozen bytes back", enum=["undo", "redo"])},
    },
    "reset": {
        "summary": "back to a bookmarked state; the one you leave is starred and undo returns",
        "request": {"name": _s("string", required=True),
                    "to": _k("string", "original, a bookmark's name, or a v_ state",
                             required=True),
                    "expect": _k("object", "the working state shown (default: where it is)"),
                    "file": _k("string", "a project target: just this file")},
    },
    "retention": {
        "summary": "version retention: its policy, a dry run of what would go, a run now, the log",
        "request": {"dry_run": _k("boolean", "true: what would go and why; false: run now"),
                    "ids": _k("boolean", "with dry_run: list every version"),
                    "log": _k("boolean", "the deletion log, newest first"),
                    "target": _k("string", "one target's plan and policy"),
                    "project": _k("string", "one project's plan and policy"),
                    "limit": _k("integer", "ids or log lines, 1..5000", default=200),
                    "at_most": _k("integer", "with dry_run false: refuse past this many")},
    },
    "workspaces": {
        "summary": "Admins can inspect, remove, erase, hold or set limits for personal workspaces.",
        "request": {"remove": _k("string", "a listed person id: remove their workspace"),
                    "erase": _k("string", "a person id: remove their workspace and every mark of it"),
                    "deleted": _k("boolean", "with erase: the person is gone, refuse their id", default=False),
                    "keep_links": _k("boolean", "with erase and deleted: detach share links for 7 days instead of revoking",
                                     default=False),
                    "prepare": _k("string", "a new person id: build their kernels now"),
                    "hold": _k("string", "a person id: stop their serve, keep their workspace, pause its lifetime"),
                    "release": _k("string", "a held person id: let them in again, with a full lifetime from now"),
                    "take_down": _k("string", "the owner console's: one share link or its id, removed with its build"),
                    "ttl_hours": _k("number", "hours after the last action, 1..8760",
                                    default=_RETENTION["personal"]["ttl_hours"]),
                    "max_mib": _k("integer", "MiB per person, 16..1048576",
                                  default=_RETENTION["personal"]["max_mib"]),
                    "results_hours": _k("number", "hours a run, capture or cache is kept, 0 (off) or 1..8760",
                                        default=_RETENTION["personal"]["results_hours"])},
    },
    "workspace_usage": {
        "summary": "this workspace's size now, by part and by kernel or project, and what can be freed",
        "request": {},
    },
    "workspace_rules": {
        "summary": "dry run of the workspace rules: idle kernels' caches, build leftovers and plan inputs "
                   "due now and each day ahead; removes nothing",
        "request": {"limit": _k("integer", "kernels listed, the most due first, 1..5000", default=50)},
    },
    "kernel_text_search": {
        "summary": "which of these kernels' source files hold q, with up to 3 lines each: 50 kernels at "
                   "most, read at idle priority within 3 s",
        "request": {"q": _k("string", "3 to 200 characters on one line, matched ignoring ASCII case",
                            required=True),
                    "kernels": _k("array", "kernel names as list_kernels gives artifact_name, in the order "
                                "to list them, 1..5000", items="string", required=True)},
    },
    "workspace_free": {
        "summary": "free what this workspace makes again when needed or nothing names; its size after; an owner's "
                   "free also covers each running person's workspace",
        "request": {"older_than_days": _k("number", "also old runs, captures, memos, build files, versions and "
                                          "folders nothing keeps; 0..3660 (0: all)"),
                    "dry_run": _k("boolean", "with older_than_days: say what would go, delete nothing",
                                  default=False),
                    "lines": _k("array", "with older_than_days: the optional lines on (ledger_h5, seed_inputs); "
                                "default both", items="string")},
    },
    "state": {
        "summary": "a target's states newest first: runs at each, the working copy, "
                   "your undo position",
        "request": {"name": _s("string", required=True),
                    "at": _k("string", "one state: its runs"),
                    "limit": _k("integer", "states, 1..500", default=30)},
    },
    "diff": {
        "summary": "two History entries, one lens",
        "request": {"name": _s("string", required=True),
                    "kind": _k("string", "the lens", required=True,
                               enum=["sass", "ncu", "ktime", "time", "trace"]),
                    "a": _k("string", "v_ state, working or run id", default="working"),
                    "b": _k("string", "same; default a's parent or previous run"),
                    "function": _s("string")},
    },
    "bookmark": {
        "summary": "star a state to come back to, or unstar it (yours only)",
        "request": {"name": _s("string", required=True),
                    "state": _k("string", "v_ state", required=True),
                    "label": _k("string", "its name (optional)"),
                    "remove": _k("boolean", "unstar", default=False),
                    "rename": _k("boolean", "label only; never stars", default=False)},
    },
    "undo_list": {
        "summary": "your undo list of a target",
        "request": {"name": _s("string", required=True)},
    },
    "checkout_repair": {
        "summary": "put the working copy back after a checkout_incomplete",
        "request": {"name": _s("string", required=True),
                    "id": _k("string", "its checkout_id", required=True)},
    },
    "compileiq_capabilities": {
        "summary": "CompileIQ on the request's server, or why not",
        "request": {"fresh": _k("boolean", "skip the 5-minute cache",
                                default=False)},
    },
    "sass_atlas": {
        "summary": "read the SASS Atlas chapters, startup card, recipes catalog, or per-arch cheat sheet",
        "request": {
            "chapter": _k("string", "chapter slug/alias, 'startup' (compact card), or 'cheat_sheet'",
                          default="overview"),
            "recipe": _k("string", "recipe slug or 'index'/'all' from the Ninja SASS recipe catalog"),
            "arch": _k("string", "target arch (sm_75..sm_120a) for startup/cheat_sheet/recipes", default="sm_120a"),
            "format": _k("string", "reply format (markdown or json)", enum=["markdown", "json"],
                         default="markdown"),
        },
        "reply": "ok, chapter, arch, chapters, markdown",
    },
    "isa_skim": {
        "summary": "query SASS mnemonics, full lines, producer/consumer pairs, recipes, and arch diffs",
        "request": {
            "kind": _k("string", "query kind (index, family, op, line, pair, recipe, startup, diff, search)",
                       enum=["index", "family", "op", "line", "pair", "recipe", "startup", "diff", "search"]),
            "op": _k("string", "exact SASS mnemonic (e.g. FFMA, UTMALDG, LOP3)"),
            "family": _k("string", "family slug or short alias (fp, int, cvt, mem, tensor, ctrl, uniform, warp, gfx)"),
            "search": _k("string", "case-insensitive substring match (not a regex) on mnemonics, descriptions, "
                                   "formulas, modifiers"),
            "diff": _k("string|array", "two architectures to compare, e.g. 'sm_89,sm_120a'"),
            "line": _k("string", "full candidate SASS instruction to decode and check silicon legality"),
            "producer": _k("string", "producer SASS op or row for silicon pair hazard/stall lookup"),
            "consumer": _k("string", "consumer SASS op or row for silicon pair hazard/stall lookup"),
            "recipe": _k("string", "recipe slug or 'index' from the Ninja SASS recipe catalog"),
            "intent": _k("string", "search result focus: lookup, write, schedule, or replace",
                         enum=["lookup", "write", "schedule", "replace"]),
            "arch": _k("string", "target architecture (default sm_120a)", default="sm_120a"),
            "arch_b": _k("string", "second architecture when diffing with arch"),
            "all_arches": _k("boolean", "include full per-arch modifier/form detail for every arch", default=False),
            "format": _k("string", "json (default) or markdown", enum=["json", "markdown"], default="json"),
        },
        "reply": "ok, schema, kind, and matching family/op/line/pair/recipe/diff/search records",
    },
    "sass_diagnose": {
        "summary": "single-call bottleneck digest: exact EIATTR_REGCOUNT, loop floors, pipe mix, banks, and findings",
        "request": {
            "name": _NAME,
            "function": _SUBJECT["function"],
            "patch_id": _s("integer"),
            "rows": _k("array", "[lo, hi] idx window; absent: whole listing", items="integer"),
            "max_hotspots": _k("integer", "top conflict and stall rows to list (1..32)", default=6),
            "block_dim": _k("integer", "threads per block (1..1024); auto-read from plan when omitted"),
            "shmem_bytes": _k("integer", "dynamic/static shared memory bytes per block; auto-read from plan"),
            "format": _k("string", "text (compact summary + JSON) or json", enum=["text", "json"], default="text"),
        },
        "reply": "ok, name, function, arch, patch_id, insns, registers, pipe_mix, bank_conflict_cy, loops, findings, bank_hotspots, stall_hotspots, text",
    },
    "sass_check": {
        "summary": "synchronous Rust sass check for exact assembly, silicon legality, alignment, reg_cap, and spans",
        "request": {
            "lines": _k("array", "SASS lines to check (1..128)", items="string"),
            "text": _k("string", "newline-separated SASS lines (alternative to lines)"),
            "arch": _k("string", "target arch (sm_75..sm_120a)", default="sm_120a"),
            "context": _k("string", "inline (__sass__ binders/scratch ok) or listing", enum=["inline", "listing"], default="inline"),
            "reg_cap": _k("integer", "optional declared regcount ceiling (16..255) to flag R# overflow"),
            "format": _k("string", "text or json", enum=["text", "json"], default="text"),
        },
        "reply": "ok, arch, context, checked, exact, all_exact, hazards_count, all_safe, lines [{i, line, op, present, pipe, cad, raw, verdict, hazards?, warnings?}], text",
    },
}
