"""Tests for the ATen semantic-variant coverage audit."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import pytest
import re
import runpy
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "torchgraph"

# torch_graph.cuda_ref_kernels is kernelbox's registry (the kbox extra). Outside this repository
# (no rsi_core) a missing kernelbox skips this module; inside it the import must work.
if importlib.util.find_spec("rsi_core") is None:
    pytest.importorskip("kernelbox")

from scripts import audit_aten_variants as audit
from torch_graph.cuda_ref_kernels import registry
from torch_graph.cuda_ref_kernels.aten_tasks import HIDDEN_PREFIX, load_module


def test_the_audit_reads_this_checkouts_kernelbox_and_kerneltools():
    """The script puts the repo's studio/kernelbox/python and studio/kerneltools/python on
    sys.path. It named torchgraph/kernelbox/python and torchgraph/kerneltools/python, which do
    not exist, so the audit read whatever copy was installed."""
    studio = ROOT.parent / "studio"
    roots = {"kernelbox": audit._KBOX_PY, "kerneltools": getattr(audit, "_KT_PY", None)}
    for name, root in roots.items():
        assert root == studio / name / "python", (name, root)
        assert (root / name / "__init__.py").is_file() and str(root) in sys.path, (name, root)


def test_the_audit_moves_this_checkouts_roots_before_another_checkouts(tmp_path, monkeypatch):
    """With another checkout's roots on sys.path before this one's, the script moves this
    checkout's torchgraph, kernelbox and kerneltools roots to the front, so its imports come
    from here. It used to leave a root that was already on sys.path where it was, so the other
    checkout answered the imports."""
    other = tmp_path / "other"
    theirs = {"torch_graph": other / "torchgraph", "kernelbox": other / "studio" / "kernelbox" / "python",
              "kerneltools": other / "studio" / "kerneltools" / "python"}
    for pkg, root in theirs.items():
        (root / pkg).mkdir(parents=True)
        (root / pkg / "__init__.py").write_text("")
    ours = {"torch_graph": audit._ROOT, "kernelbox": audit._KBOX_PY, "kerneltools": audit._KT_PY}
    mine = [str(r) for r in ours.values()]
    monkeypatch.setattr(sys, "path", [str(r) for r in theirs.values()] + mine
                        + [p for p in sys.path if p not in mine])
    runpy.run_path(audit.__file__, run_name="audit_path_probe")
    for pkg, root in ours.items():
        # the path finder ignores sys.modules, so it answers as a fresh process would
        spec = importlib.machinery.PathFinder.find_spec(pkg, sys.path)
        assert spec is not None and Path(spec.origin).resolve().is_relative_to(root.resolve()), \
            (pkg, spec and spec.origin)


def _axes_for(op_name: str) -> dict[str, dict]:
    report = audit.build_report(ops=[op_name])
    assert report["registry_op_count"] == 1
    assert report["ops"][0]["op"] == op_name
    return {axis["name"]: axis for axis in report["ops"][0]["axes"]}


def _unrepresented_value_overloads(*op_names: str) -> set[str]:
    report = audit.build_report(ops=list(op_names) if op_names else None)
    rows = report["overload_scope"]["value_contract_unrepresented"]
    return {f"{row['aten']}.{row['overload']}" for row in rows}


def _variant_states(op_name: str, arg_name: str) -> set[str]:
    states = audit._semantic_variant_index(audit.OPS[op_name])
    return states[arg_name]


def _variant_by_tag(op_name: str) -> dict[str, dict]:
    return {
        str(item["tag"]): item
        for item in audit.OPS[op_name].get("semantic_variants", ())
    }


def _variant_tag(spec: dict, idx: int) -> str:
    return str(spec.get("tag") or f"variant_{idx}")


def _normalized_overload_name(raw: object) -> str:
    return "" if str(raw) in {"", "default"} else str(raw)


def _covered_variant_argument_names(
    report: dict,
    registry_op_names: list[str],
) -> dict[str, set[str]]:
    op_reports = {item["op"]: item for item in report["ops"]}
    out: dict[str, set[str]] = {}
    for op_name in registry_op_names:
        op_report = op_reports.get(op_name, {})
        covered = {
            axis["name"]
            for axis in op_report.get("axes", ())
            if axis.get("coverage") in {
                "covered",
                "dtype_gated_single_value",
                "legal_single_value",
            }
        }
        for variant in registry.OPS[op_name].get("semantic_variants") or ():
            covered.update(
                str(key) for key in (variant.get("argument_variants") or {})
            )
        out[op_name] = covered
    return out


def _behavior_axis_names(schema, *, skip_arg) -> list[str]:
    names = []
    for arg in schema.arguments:
        if arg.name in audit._IGNORED_SCHEMA_ARGS:
            continue
        if skip_arg(arg):
            continue
        axis = audit._axis_from_arg(arg, None, False)
        if axis is not None:
            names.append(axis["name"])
    return names


def _assert_binary_broadcast_covered(op_name: str, rhs_name: str = "other"):
    required = {
        "same_shape",
        "broadcast_last_dim",
        "broadcast_last_dim_keepdim",
        "broadcast_first_dim_keepdim",
        "broadcast_all_keepdim",
        "broadcast_scalar_keepdim",
        "broadcast_scalar_tensor",
    }
    assert required <= _variant_states(op_name, "self")
    assert required <= _variant_states(op_name, rhs_name)


def test_hidden_exact_cases_cover_every_semantic_variant_with_special_and_random_seed():
    missing = []
    for op_name, entry in sorted(registry.OPS.items()):
        variants = tuple(entry.get("semantic_variants") or ())
        if not variants:
            continue
        hidden = load_module(HIDDEN_PREFIX + op_name)
        by_variant = defaultdict(set)
        for case in getattr(hidden, "exact_cases", ()):
            by_variant[str(case.get("variant"))].add(int(case.get("seed")))
        for idx, variant in enumerate(variants):
            tag = _variant_tag(variant, idx)
            if {0, 1} - by_variant[tag]:
                missing.append((op_name, tag, sorted(by_variant[tag])))

    assert missing == []


def test_semantic_variants_have_known_specialization_metadata():
    allowed = {
        "forward_noop_flags",
        "metadata_only_layout",
        "runtime_broadcast_indexing",
        "runtime_flags",
        "same_kernel_fixture",
        "same_shape_direct",
        "shape_family",
    }
    bad = []
    for op_name, entry in sorted(registry.OPS.items()):
        for idx, variant in enumerate(entry.get("semantic_variants") or ()):
            raw = str(variant.get("specialization", ""))
            parts = {part for part in raw.split("+") if part}
            if not parts or parts - allowed:
                bad.append((op_name, _variant_tag(variant, idx), raw))

    assert bad == []


def test_runtime_flags_variants_have_runtime_context():
    bad = []
    for op_name, entry in sorted(registry.OPS.items()):
        for idx, variant in enumerate(entry.get("semantic_variants") or ()):
            raw = str(variant.get("specialization", ""))
            parts = {part for part in raw.split("+") if part}
            if "runtime_flags" in parts and not variant.get("context"):
                bad.append((op_name, _variant_tag(variant, idx)))

    assert bad == []


def _nested_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _nested_strings(key)
            yield from _nested_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _nested_strings(item)


def test_semantic_variant_context_keys_are_runtime_live():
    dead = []
    for op_name, entry in sorted(registry.OPS.items()):
        # "Live" keys are the names a variant's runtime `context` value can
        # actually reach the kernel through: launch dims, runtime params, derived
        # shape vars, declared `defines`, and the broadcast-spec keys (BCAST_*,
        # the documented no-op/broadcast allowlist). A context key not in any of
        # these AND not referenced anywhere in the plan strings is provably dead
        # — it would make a "runtime_flags" variant secretly identical to base.
        live_keys = (
            set(entry.get("dims") or {})
            | set(entry.get("params") or {})
            | set(entry.get("derived") or {})
            | set(entry.get("defines") or {})
            | {str(key) for key, _ in entry.get("broadcast_specs") or ()}
        )
        plan_text = "\n".join(_nested_strings(entry.get("plan") or {}))

        for idx, variant in enumerate(entry.get("semantic_variants") or ()):
            for key in variant.get("context") or {}:
                if key in live_keys:
                    continue
                if re.search(rf"\b{re.escape(str(key))}\b", plan_text):
                    continue
                dead.append((op_name, _variant_tag(variant, idx), key))

    assert dead == []


# Args that are legitimately not behavior axes for the FP32 CUDA value contract:
# device/dtype/layout/etc. plumbing (already _IGNORED_SCHEMA_ARGS) and output-
# alias storage args (out=, values=, indices=, ...). Everything else with a
# default MUST be recognized by the audit's classifier, or it is a silent gap.
_COMPLETENESS_ALLOWLIST = (
    set(audit._IGNORED_SCHEMA_ARGS) | set(audit._OUTPUT_ALIAS_ARG_NAMES)
)


def _resolve_fixture_call_and_schema(op_name, entry, resolver):
    """Re-derive the (call, schema) the audit binds for an op, or (None, None)."""
    fixture = (
        audit._MANUAL_FIXTURES.get(op_name)
        or resolver.fixture(op_name)
        or audit._fixture_from_expected_source(op_name, entry)
    )
    call = audit._fixture_call(fixture)
    target = audit._aten_target(call)
    if call is None or target is None:
        return None, None
    schema = audit._schema(*target)
    return (call, schema) if schema is not None else (None, None)


def test_every_bound_schema_arg_is_classified_or_allowlisted():
    """Completeness guard (closes the 'novel behavior arg silently dropped' hole).

    The audit recognizes behavior axes by a hand-maintained set of arg
    names/types; an unrecognized non-tensor arg falls through `_axis_from_arg`
    returning None and is silently treated as non-behavioral, so a future op
    could carry an undeclared, unvalidated behavior axis. This test fails if any
    bound non-tensor schema arg WITH a default is neither classified by the audit
    nor explicitly allowlisted — forcing a human decision (add it to a name set,
    or justify it in the allowlist) instead of silent omission.
    """
    resolver = audit.RawAtenResolver()
    violations = []
    for op_name, entry in sorted(registry.OPS.items()):
        call, schema = _resolve_fixture_call_and_schema(op_name, entry, resolver)
        if call is None:
            continue
        for arg, node, from_default in audit._bound_schema_arguments(call, schema):
            if audit._is_tensor_type(arg) and not audit._is_optional_tensor_type(arg):
                continue  # plain tensors are never behavior axes
            if audit._axis_from_arg(arg, node, from_default) is not None:
                continue  # classified into an axis
            if arg.name in _COMPLETENESS_ALLOWLIST:
                continue  # plumbing / output-alias storage
            if audit._default_value(arg) is audit._NO_DEFAULT:
                continue  # no default => fixture must pass it => visible
            violations.append(
                (op_name, arg.name, str(arg.type))
            )
    assert violations == [], (
        "unrecognized behavior args (add to an audit name set or the allowlist): "
        f"{violations}"
    )


def test_completeness_guard_is_not_vacuous():
    """Prove the completeness guard would actually fire for a novel int arg."""

    class _FakeArg:
        name = "made_up_mode"
        type = "int"
        kwarg_only = False

        def has_default_value(self):
            return True

        @property
        def default_value(self):
            return 0

    arg = _FakeArg()
    # A novel discrete-mode int arg is not recognized -> would be flagged.
    assert audit._axis_from_arg(arg, None, False) is None
    assert arg.name not in _COMPLETENESS_ALLOWLIST
    assert audit._default_value(arg) is not audit._NO_DEFAULT


def test_expected_raises_without_active_variant_for_variant_op():
    """The variant side-channel must fail loudly, not grade vs variant[0].

    The deployed evaluator calls expected() with no case arg, so the active
    variant rides a module global set by inputs(). If it is unset for a
    variant-bearing op, the old code silently used _semantic_variants[0]; it now
    RAISES. The raise happens before any CUDA work, so this is CPU-testable.
    """
    op = next(n for n, e in sorted(registry.OPS.items()) if e.get("semantic_variants"))
    hidden = load_module(HIDDEN_PREFIX + op)
    hidden._current_variant = None
    raised = ""
    try:
        hidden.expected([])
    except RuntimeError as exc:
        raised = str(exc)
    assert raised, f"expected() must raise for {op} with no active variant"
    assert "variant" in raised.lower()


def test_semantic_variant_tags_are_unique_per_op():
    duplicates = []
    for op_name, entry in sorted(registry.OPS.items()):
        tags = [
            _variant_tag(variant, idx)
            for idx, variant in enumerate(entry.get("semantic_variants") or ())
        ]
        repeated = sorted(tag for tag, count in Counter(tags).items() if count > 1)
        if repeated:
            duplicates.append((op_name, repeated))

    assert duplicates == []


_INTENTIONAL_NON_SCHEMA_VARIANT_KEYS = {
    # Overload-presence markers: these describe an argument being absent on
    # one overload while present on another represented overload.
    ("any", "dim"),
    ("any", "keepdim"),
    ("arange", "start"),
    ("arange", "step"),
    ("eye", "m"),
    ("mean", "dim"),
    ("mean", "keepdim"),
    ("prod", "dim"),
    ("prod", "keepdim"),
    ("round", "decimals"),
    ("squeeze", "dim"),
    ("sum", "dim"),
    ("sum", "keepdim"),
    ("var", "dim"),
    # Cross-overload / case metadata that is not an ATen schema argument.
    ("arange", "overload"),
    ("linspace", "endpoint_overload"),
    ("addmm", "out_dtype"),
    ("baddbmm", "out_dtype"),
    ("bmm", "out_dtype"),
    ("mm", "out_dtype"),
    ("rand", "generator"),
    ("rand", "rng_seed"),
    ("randn", "generator"),
    ("randn", "rng_seed"),
    ("randperm", "generator"),
    ("randperm", "rng_seed"),
}


def test_semantic_variant_argument_keys_are_schema_or_documented_meta_axes():
    report = audit.build_report()
    op_reports = {item["op"]: item for item in report["ops"]}
    unexpected = []

    for op_name, entry in sorted(registry.OPS.items()):
        aten = op_reports.get(op_name, {}).get("aten")
        if not isinstance(aten, str) or "." not in aten:
            continue
        target_op, base_overload = aten.rsplit(".", 1)
        for idx, variant in enumerate(entry.get("semantic_variants") or ()):
            overload = str(variant.get("aten_overload") or base_overload)
            schema = audit._schema(target_op, overload)
            if schema is None:
                unexpected.append((
                    op_name, _variant_tag(variant, idx),
                    overload, "<missing schema>",
                ))
                continue
            schema_args = {arg.name for arg in schema.arguments}
            for key in variant.get("argument_variants") or {}:
                if key in schema_args:
                    continue
                if (op_name, str(key)) in _INTENTIONAL_NON_SCHEMA_VARIANT_KEYS:
                    continue
                unexpected.append((
                    op_name, _variant_tag(variant, idx), overload, key,
                ))

    assert unexpected == []


def test_overload_changing_variants_define_variant_expected_function():
    report = audit.build_report()
    base_overloads = {}
    for op_report in report["ops"]:
        aten = op_report.get("aten")
        if isinstance(aten, str) and "." in aten:
            _, overload = aten.rsplit(".", 1)
            base_overloads[op_report["op"]] = _normalized_overload_name(
                overload)

    missing_expected = []
    for op_name, entry in sorted(registry.OPS.items()):
        base_overload = base_overloads.get(op_name)
        if base_overload is None:
            continue
        for idx, variant in enumerate(entry.get("semantic_variants") or ()):
            overload = variant.get("aten_overload")
            if overload is None:
                continue
            if _normalized_overload_name(overload) == base_overload:
                continue
            if callable(variant.get("expected_fn")):
                continue
            missing_expected.append((
                op_name,
                _variant_tag(variant, idx),
                overload,
                f"base={base_overload or 'default'}",
            ))

    assert missing_expected == []


def test_semantic_variant_product_preserves_extra_overload_metadata():
    combined = registry._variant_product(
        (
            {
                "tag": "base",
                "context": {"BASE": 1},
                "argument_variants": {"alpha": "parameterized_numeric_values"},
                "specialization": "runtime_flags",
            },
        ),
        (
            {
                "tag": "extra",
                "aten_overload": "Tensor",
                "context": {"EXTRA": 2},
                "argument_variants": {"other": "broadcast_last_dim"},
                "specialization": "runtime_broadcast_indexing",
            },
        ),
    )

    assert combined == (
        {
            "tag": "base_extra",
            "aten_overload": "Tensor",
            "context": {"BASE": 1, "EXTRA": 2},
            "argument_variants": {
                "alpha": "parameterized_numeric_values",
                "other": "broadcast_last_dim",
            },
            "inputs_fn": None,
            "expected_fn": None,
            "tensor_names": None,
            "specialization": "runtime_flags+runtime_broadcast_indexing",
        },
    )
    assert registry._variant_product(
        ({"tag": "base"},), ({"tag": "extra", "aten_overload": "Scalar"},)
    )[0]["aten_overload"] == "Scalar"


def test_semantic_variant_tensor_name_overrides_are_valid():
    bad = []
    for op_name, entry in sorted(registry.OPS.items()):
        base_names = tuple(entry.get("tensor_names") or ())
        base_name_set = set(base_names)
        for idx, variant in enumerate(entry.get("semantic_variants") or ()):
            raw_names = variant.get("tensor_names")
            if not raw_names:
                continue

            tag = _variant_tag(variant, idx)
            names = tuple(raw_names)
            if not names:
                bad.append((op_name, tag, "empty_names"))
            if any(not isinstance(name, str) or not name for name in names):
                bad.append((op_name, tag, "non_string_name", names))
            if len(set(names)) != len(names):
                bad.append((op_name, tag, "duplicate_names", names))
            owns_inputs = callable(variant.get("inputs_fn"))
            if not owns_inputs and not set(names) <= base_name_set:
                bad.append((op_name, tag, "unknown_name", names, base_names))
            if not owns_inputs and len(names) > len(base_names):
                bad.append((op_name, tag, "too_many_names", names, base_names))
            if not callable(variant.get("expected_fn")):
                bad.append((op_name, tag, "missing_expected_fn"))

    assert bad == []


def test_simple_runtime_variants_are_covered():
    expected = {
        "mse_loss": {
            "reduction": ["mean", "none", "sum"],
        },
        "mse_loss_backward": {
            "reduction": ["mean", "none", "sum"],
        },
        "index_put": {
            "accumulate": ["false", "true"],
        },
        "grid_sampler_2d": {
            "align_corners": ["false", "true"],
            "interpolation_mode": ["bicubic", "bilinear", "nearest"],
            "padding_mode": ["border", "reflection", "zeros"],
        },
        "leaky_relu_backward": {
            "self_is_result": ["false", "true"],
            "negative_slope": ["parameterized_numeric_values"],
        },
    }

    for op_name, axes_expected in expected.items():
        axes = _axes_for(op_name)
        for name, states in axes_expected.items():
            assert axes[name]["coverage"] == (
                "parameterized_single_family" if states is None else "covered"
            )
            if states is not None:
                assert axes[name]["covered_states"] == states


def test_linspace_tensor_endpoint_overloads_are_covered():
    missing = _unrepresented_value_overloads("linspace")

    assert "linspace.Tensor_Tensor" not in missing
    assert "linspace.Tensor_Scalar" not in missing
    assert "linspace.Scalar_Tensor" not in missing
    assert {
        "Scalar_Scalar",
        "Tensor_Tensor",
        "Tensor_Scalar",
        "Scalar_Tensor",
    } <= _variant_states("linspace", "endpoint_overload")


def test_no_input_creation_overloads_that_change_tensors_are_covered():
    missing = _unrepresented_value_overloads("arange", "eye")

    assert "arange.default" not in missing
    assert "arange.start" not in missing
    assert "eye.default" not in missing
    assert {
        "end_only",
        "start_end",
        "start_end_step",
    } <= _variant_states("arange", "overload")
    assert "representative_legal_values" in _variant_states("eye", "m")


def test_random_generator_overloads_are_covered_explicitly():
    missing = _unrepresented_value_overloads("rand", "randn", "randperm")

    assert "rand.generator" not in missing
    assert "randn.generator" not in missing
    assert "randperm.generator" not in missing
    for op_name in ("rand", "randn", "randperm"):
        assert {"absent", "present"} <= _variant_states(op_name, "generator")
        assert "representative_legal_values" in _variant_states(
            op_name, "rng_seed")


def test_tensor_returning_named_creation_overloads_are_not_scalar_only():
    report = audit.build_report()
    scalar_bad = [
        f"{row['aten']}.{row['overload']}"
        for row in report["overload_scope"]["records"]
        if row["category"] == "scalar_python_only"
        and (
            audit._schema_has_tensor_value_arg(
                audit._schema(row["aten"], row["overload"]))
            or audit._schema_has_tensor_return(
                audit._schema(row["aten"], row["overload"]))
        )
    ]

    assert scalar_bad == []


def test_python_container_only_overloads_do_not_return_tensors():
    report = audit.build_report()
    bad = []
    for row in report["overload_scope"]["records"]:
        if row["category"] != "python_container_only":
            continue
        schema = audit._schema(row["aten"], row["overload"])
        if schema is None:
            bad.append((row["aten"], row["overload"], "<missing schema>"))
            continue
        if audit._schema_has_tensor_return(schema):
            bad.append((row["aten"], row["overload"], row["schema"]))

    assert bad == []


def test_variant_audit_has_no_missing_or_partial_axes():
    report = audit.build_report()

    assert report["summary"]["gap_ops"] == []
    assert not [
        (item["op"], axis["name"], axis["coverage"])
        for item in report["ops"]
        for axis in item.get("axes", [])
        if axis.get("coverage") in {"missing", "partial"}
    ]


def test_no_behavior_status_excludes_explicit_semantic_variants():
    report = audit.build_report()
    by_op = {item["op"]: item for item in report["ops"]}

    assert by_op["where"]["status"] == "explicit_variants_no_schema_axes"
    assert by_op["div"]["status"] == "explicit_variants_no_schema_axes"
    assert by_op["round"]["status"] == "explicit_variants_no_schema_axes"
    assert by_op["alias"]["status"] == "no_behavior_variant_axes_detected"

    assert not [
        (item["op"], item["semantic_variants"])
        for item in report["ops"]
        if item["status"] == "no_behavior_variant_axes_detected"
        and item["semantic_variants"]
    ]


def test_index_hacked_twin_overloads_are_represented():
    gaps = _unrepresented_value_overloads("index", "index_put")

    assert "index.Tensor_hacked_twin" not in gaps
    assert "index_put.hacked_twin" not in gaps
    assert "first_dim_tensor_hacked_twin" in _variant_by_tag("index")
    assert "paired_tensor_indices_hacked_twin" in _variant_by_tag("index")
    assert any(
        tag.endswith("_hacked_twin")
        for tag in _variant_by_tag("index_put")
    )


def test_out_alias_classifier_does_not_treat_input_indices_as_outputs():
    report = audit.build_report(ops=["index"])
    records = {
        row["overload"]: row["category"]
        for row in report["overload_scope"]["records"]
        if row["aten"] == "index"
    }

    assert "Tensor_hacked_twin" not in records
    assert records["Tensor_out"] == "out_alias"
    assert records["list_Tensor"] == "python_container_only"


def test_out_alias_classifier_requires_writable_output_argument():
    report = audit.build_report(ops=["flatten"])
    records = {
        row["overload"]: row["category"]
        for row in report["overload_scope"]["records"]
        if row["aten"] == "flatten"
    }

    assert records["named_out_dim"] == "named_tensor"


def test_out_alias_overloads_do_not_hide_uncovered_behavior_axes():
    report = audit.build_report()
    uncovered = []

    for row in report["overload_scope"]["records"]:
        if row["category"] != "out_alias":
            continue
        schema = audit._schema(row["aten"], row["overload"])
        if schema is None:
            uncovered.append((row["aten"], row["overload"], "<missing schema>"))
            continue

        behavior_axes = _behavior_axis_names(
            schema, skip_arg=audit._is_output_alias_arg)
        if not behavior_axes:
            continue
        candidate_coverage = _covered_variant_argument_names(
            report, row["represented_registry_ops"])

        for axis_name in behavior_axes:
            if not any(axis_name in covered
                       for covered in candidate_coverage.values()):
                uncovered.append((
                    f"{row['aten']}.{row['overload']}",
                    axis_name,
                    row["represented_registry_ops"],
                ))

    assert uncovered == []


_NAMED_TENSOR_METADATA_ARGS = {
    "dim",
    "dim0",
    "dim1",
    "dim2",
    "dims",
    "end_dim",
    "names",
    "outdim",
    "out_dim",
    "start_dim",
}


def test_named_tensor_overloads_only_add_name_metadata_axes():
    report = audit.build_report()
    uncovered = []

    for row in report["overload_scope"]["records"]:
        if row["category"] != "named_tensor":
            continue
        schema = audit._schema(row["aten"], row["overload"])
        if schema is None:
            uncovered.append((row["aten"], row["overload"], "<missing schema>"))
            continue

        assert any(
            arg.name in _NAMED_TENSOR_METADATA_ARGS and "str" in str(arg.type)
            for arg in schema.arguments
        ), row["schema"]

        behavior_axes = _behavior_axis_names(
            schema,
            skip_arg=lambda arg: (
                arg.name in _NAMED_TENSOR_METADATA_ARGS
                and "str" in str(arg.type)
            ),
        )
        if not behavior_axes:
            continue
        candidate_coverage = _covered_variant_argument_names(
            report, row["represented_registry_ops"])

        for axis_name in behavior_axes:
            if not any(axis_name in covered
                       for covered in candidate_coverage.values()):
                uncovered.append((
                    f"{row['aten']}.{row['overload']}",
                    axis_name,
                    row["represented_registry_ops"],
                ))

    assert uncovered == []


def test_inplace_alias_bucket_is_not_hiding_tensor_returning_overloads():
    report = audit.build_report()
    bad = []

    for row in report["overload_scope"]["records"]:
        if row["category"] != "inplace_alias":
            continue
        schema = audit._schema(row["aten"], row["overload"])
        if schema is None:
            bad.append((row["aten"], row["overload"], "<missing schema>"))
            continue
        if audit._schema_has_tensor_value_arg(schema):
            bad.append((row["aten"], row["overload"], row["schema"]))

    assert bad == []


def test_common_reduction_axis_and_keepdim_variants_are_covered():
    for op_name in ("sum", "any", "argmax", "argmin"):
        axes = _axes_for(op_name)
        assert axes["dim"]["coverage"] == "covered"
        expected_dim_states = {"all_valid_axes", "negative_axis_aliases"}
        if op_name in {"sum", "any"}:
            expected_dim_states.add("absent")
        assert expected_dim_states <= set(axes["dim"]["covered_states"])
        assert axes["keepdim"]["coverage"] == "covered"
        expected_keepdim_states = {"false", "true"}
        if op_name in {"sum", "any"}:
            expected_keepdim_states.add("absent")
        assert expected_keepdim_states <= set(axes["keepdim"]["covered_states"])


def test_common_binary_tensor_ops_cover_broadcast_shapes():
    for op_name in (
        "add",
        "sub",
        "mul",
        "div",
        "maximum",
        "minimum",
        "eq",
        "ne",
        "gt",
        "lt",
        "atan2",
        "fmod",
        "hypot",
        "copysign",
        "ge",
        "le",
        "logical_and",
        "logical_or",
        "logical_xor",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
    ):
        _assert_binary_broadcast_covered(op_name)
    _assert_binary_broadcast_covered("pow", rhs_name="exponent")


def test_broadcast_specialization_metadata_distinguishes_direct_path():
    atan2 = _variant_by_tag("atan2")
    assert atan2["same_shape"]["specialization"] == "same_shape_direct"
    assert (
        atan2["self_last_dim"]["specialization"]
        == "runtime_broadcast_indexing"
    )

    add = _variant_by_tag("add")
    assert (
        add["alpha_default_same_shape"]["specialization"]
        == "runtime_flags+same_shape_direct"
    )
    assert (
        add["alpha_default_self_last_dim"]["specialization"]
        == "runtime_flags+runtime_broadcast_indexing"
    )

    where = _variant_by_tag("where")
    assert where["same_shape"]["specialization"] == "same_shape_direct"
    assert (
        where["arg0_last_dim"]["specialization"]
        == "runtime_broadcast_indexing"
    )


def test_broadcast_specialization_matches_declared_states():
    bad = []

    for op_name, entry in sorted(registry.OPS.items()):
        for idx, variant in enumerate(entry.get("semantic_variants") or ()):
            tag = _variant_tag(variant, idx)
            parts = {
                part
                for part in str(variant.get("specialization", "")).split("+")
                if part
            }
            argument_states = {
                str(value)
                for value in (variant.get("argument_variants") or {}).values()
            }
            broadcast_states = {
                str(value)
                for value in (variant.get("broadcast_states") or {}).values()
            }

            if "same_shape_direct" in parts:
                if any(state.startswith("broadcast_")
                       for state in argument_states):
                    bad.append((op_name, tag, "direct_has_broadcast_arg"))
                if any(state != "same_shape" for state in broadcast_states):
                    bad.append((op_name, tag, "direct_has_broadcast_state"))

            if "runtime_broadcast_indexing" in parts:
                states = argument_states | broadcast_states
                if not any(state.startswith("broadcast_") for state in states):
                    bad.append((op_name, tag, "broadcast_path_without_state"))

    assert bad == []


def _scalar_exprs(step: dict) -> set[str]:
    return {
        str(param["expr"])
        for param in step.get("params", ())
        if isinstance(param, dict) and "expr" in param
    }


_BCAST_MODE_RE = re.compile(
    r"\b(?:BCAST_[A-Z0-9_]+|[A-Z0-9_]*_?BCAST[A-Z0-9_]*)\b"
)


def _broadcast_path_ops():
    for op_name, entry in sorted(audit.OPS.items()):
        path_names = {
            getattr(spec, "name", None)
            for spec in entry.get("path_specs", ())
        }
        if {"same_shape", "broadcast"} <= path_names:
            yield op_name, entry


def _step_source(entry: dict, step: dict) -> str:
    kernels = entry["kernel"]
    if isinstance(kernels, str):
        return kernels
    return kernels[int(step.get("kernel", 0))]


def test_broadcast_launch_paths_avoid_indexing_for_same_shape_cases():
    seen = []
    for op_name, entry in _broadcast_path_ops():
        steps = entry["plan"]["steps"]
        same_steps = [step for step in steps if step.get("path") == "same_shape"]
        broadcast_steps = [step for step in steps if step.get("path") == "broadcast"]
        assert len(same_steps) == 1, op_name
        assert broadcast_steps, op_name

        same = same_steps[0]
        mode_keys = set(_BCAST_MODE_RE.findall(str(same.get("when", ""))))
        assert mode_keys, op_name
        assert all(f"{key} == 0" in same["when"] for key in mode_keys)
        assert "total" in _scalar_exprs(same)
        assert not (set(mode_keys) & _scalar_exprs(same))
        assert "row = i / cols" not in _step_source(entry, same)

        for broadcast in broadcast_steps:
            assert set(mode_keys) <= _scalar_exprs(broadcast)
            assert {"d0", "d1"} <= _scalar_exprs(broadcast)
        assert any("row = i / cols" in _step_source(entry, step)
                   for step in broadcast_steps)
        seen.append(op_name)

    assert {"add", "where", "clamp", "bitwise_and"} <= set(seen)


def test_local_plan_dispatch_lets_variant_context_override_broadcast_flags():
    for op_name, entry in _broadcast_path_ops():
        plan = entry["plan"]
        same = next(step for step in plan["steps"]
                    if step.get("path") == "same_shape")
        mode_keys = set(_BCAST_MODE_RE.findall(str(same.get("when", ""))))
        context = {key: 0 for key in mode_keys}
        context.update({"d0": 32, "d1": 64})
        output_vars = registry._plan_output_vars(plan, context)

        assert not (mode_keys & set(output_vars)), op_name
        assert output_vars["total"] == "d0*d1"

        dispatch_plan = registry._plan_with_output_vars(plan, output_vars)
        assert not (mode_keys & set(dispatch_plan["vars"])), op_name


def test_plan_vars_do_not_drift_from_registry_derived_shapes():
    mismatches = []
    for op_name, entry in sorted(registry.OPS.items()):
        derived = dict(entry.get("derived") or {})
        plan_vars = dict((entry.get("plan") or {}).get("vars") or {})
        for name in sorted(set(derived) & set(plan_vars)):
            derived_expr = str(derived[name]).replace(" ", "")
            plan_expr = str(plan_vars[name]).replace(" ", "")
            if derived_expr == plan_expr:
                continue
            mismatches.append((op_name, name, derived[name], plan_vars[name]))

    assert mismatches == []


def test_broadcast_modes_are_inferred_from_runtime_shapes():
    ctx = registry._broadcast_context_from_inputs(
        registry.OPS["add"],
        [
            registry.torch.empty(64),
            registry.torch.empty(32, 64),
        ],
        {},
    )
    assert ctx == {"d0": 32, "d1": 64, "BCAST_A": 1, "BCAST_B": 0}

    ctx = registry._broadcast_context_from_inputs(
        registry.OPS["where"],
        [
            registry.torch.empty(32, 1, dtype=registry.torch.bool),
            registry.torch.empty(1, 64),
            registry.torch.empty(()),
        ],
        {"d0": 32, "d1": 64},
    )
    assert ctx == {
        "WHERE_COND_BCAST": 2,
        "WHERE_X_BCAST": 1,
        "WHERE_Y_BCAST": 3,
    }

    ctx = registry._broadcast_context_from_inputs(
        registry.OPS["masked_fill"],
        [
            registry.torch.empty(32, 64),
            registry.torch.empty(1, 64, dtype=registry.torch.bool),
            registry.torch.empty(()),
        ],
        {"d0": 32, "d1": 64},
    )
    assert ctx == {"MASKED_FILL_MASK_BCAST": 1}


def test_matmul_out_dtype_overloads_are_first_class_fp32_variants():
    for op_name in ("mm", "bmm", "addmm", "baddbmm"):
        assert {"absent", "float32"} <= _variant_states(op_name, "out_dtype")
        tags = _variant_by_tag(op_name)
        assert any(not tag.endswith("_out_dtype_float32") for tag in tags)
        assert any(tag.endswith("_out_dtype_float32") for tag in tags)

    gaps = _unrepresented_value_overloads("mm", "bmm", "addmm", "baddbmm")
    assert gaps == set()

    report = audit.build_report(ops=["mm", "bmm", "addmm", "baddbmm"])
    dtype_rows = [
        row for row in report["overload_scope"]["records"]
        if row["category"] == "dtype_device_layout"
    ]
    assert dtype_rows == []


def test_matmul_addend_broadcasts_keep_same_shape_fast_path():
    addmm = _variant_by_tag("addmm")
    assert (
        addmm["default_same_shape"]["specialization"]
        == "runtime_flags+same_shape_direct"
    )
    assert (
        addmm["default_columns"]["specialization"]
        == "runtime_flags+runtime_broadcast_indexing"
    )

    baddbmm = _variant_by_tag("baddbmm")
    assert (
        baddbmm["default_same_shape"]["specialization"]
        == "runtime_flags+same_shape_direct"
    )
    assert (
        baddbmm["default_matrix"]["specialization"]
        == "runtime_flags+runtime_broadcast_indexing"
    )


def test_where_overloads_are_represented():
    gaps = _unrepresented_value_overloads("where", "where_default")

    assert "where.ScalarOther" not in gaps
    assert "where.ScalarSelf" not in gaps
    assert "where.Scalar" not in gaps
    assert "where.default" not in gaps


def test_where_scalar_overloads_cover_tensor_condition_broadcasts():
    required = {
        "same_shape",
        "broadcast_last_dim",
        "broadcast_last_dim_keepdim",
        "broadcast_first_dim_keepdim",
        "broadcast_all_keepdim",
        "broadcast_scalar_keepdim",
        "broadcast_scalar_tensor",
    }
    variants = tuple(audit.OPS["where"].get("semantic_variants") or ())

    def states(overload, arg):
        return {
            (variant.get("argument_variants") or {}).get(arg)
            for variant in variants
            if variant.get("aten_overload") == overload
        }

    assert required <= states("ScalarOther", "condition")
    assert required <= states("ScalarOther", "self")
    assert states("ScalarOther", "other") == {"scalar"}
    assert required <= states("ScalarSelf", "condition")
    assert required <= states("ScalarSelf", "other")
    assert states("ScalarSelf", "self") == {"scalar"}


def test_scatter_value_and_legacy_reduce_overloads_are_represented():
    gaps = _unrepresented_value_overloads("scatter")

    assert "scatter.value" not in gaps
    assert "scatter.reduce" not in gaps
    assert "scatter.value_reduce" not in gaps


def test_scatter_write_ops_use_independent_source_tensors():
    for op_name in ("select_scatter", "slice_scatter"):
        names = [spec.name for spec in registry.OPS[op_name]["tensors"]]
        assert names == ["self", "src"]


def test_simple_float_overload_batch_is_represented():
    gaps = _unrepresented_value_overloads("copysign", "lerp", "masked_fill")

    assert "copysign.Scalar" not in gaps
    assert "lerp.Scalar" not in gaps
    assert "masked_fill.Tensor" not in gaps


def test_bitwise_scalar_overloads_are_represented():
    gaps = _unrepresented_value_overloads(
        "bitwise_and", "bitwise_or", "bitwise_xor")

    for name in ("bitwise_and", "bitwise_or", "bitwise_xor"):
        assert f"{name}.Scalar" not in gaps
        assert f"{name}.Scalar_Tensor" not in gaps


def test_shape_preserving_overload_batch_is_represented():
    gaps = _unrepresented_value_overloads(
        "sort", "squeeze", "upsample_bilinear2d", "upsample_nearest2d")

    assert "sort.stable" not in gaps
    assert "squeeze.default" not in gaps
    assert "squeeze.dims" not in gaps
    assert "upsample_bilinear2d.default" not in gaps
    assert "upsample_nearest2d.default" not in gaps


def test_tensor_bound_clamp_overloads_are_represented():
    gaps = _unrepresented_value_overloads("clamp", "clamp_min")

    assert "clamp.Tensor" not in gaps
    assert "clamp_min.Tensor" not in gaps


def test_reduce_all_overloads_are_represented():
    gaps = _unrepresented_value_overloads(
        "sum", "mean", "prod", "any", "var")

    assert "sum.default" not in gaps
    assert "mean.default" not in gaps
    assert "prod.default" not in gaps
    assert "any.default" not in gaps
    assert "any.dims" not in gaps
    assert "var.default" not in gaps
    assert "var.dim" not in gaps


def test_numeric_mode_overloads_are_represented():
    gaps = _unrepresented_value_overloads("div", "div_scalar", "round")

    assert "div.Tensor_mode" not in gaps
    assert "div.Scalar_mode" not in gaps
    assert "round.decimals" not in gaps


def test_rsub_tensor_overload_is_represented():
    gaps = _unrepresented_value_overloads("rsub")

    assert "rsub.Tensor" not in gaps


def test_narrow_tensor_start_overload_is_represented():
    gaps = _unrepresented_value_overloads("narrow")

    assert "narrow.Tensor" not in gaps


def test_forward_slice_select_narrow_axis_variants_are_covered():
    for op_name in (
        "slice",
        "select",
        "narrow",
        "select_scatter",
        "slice_scatter",
    ):
        axes = _axes_for(op_name)
        assert axes["dim"]["coverage"] == "covered"
        assert axes["dim"]["covered_states"] == [
            "all_valid_axes",
            "negative_axis_aliases",
        ]

    for op_name, names in {
        "slice": ("start", "end"),
        "select": ("index",),
        "narrow": ("start", "length"),
        "select_scatter": ("index",),
        "slice_scatter": ("start", "end"),
    }.items():
        axes = _axes_for(op_name)
        for name in names:
            assert axes[name]["coverage"] == "covered"
            expected = ["representative_legal_values"]
            if op_name == "narrow" and name == "start":
                expected.append("zero_dim_int_tensor")
            assert axes[name]["covered_states"] == expected


def test_split_list_overloads_are_represented():
    gaps = _unrepresented_value_overloads("split", "split_list")

    assert "split.default" not in gaps
    assert "split.sizes" not in gaps


def test_native_batch_norm_legit_no_stats_is_represented():
    gaps = _unrepresented_value_overloads(
        "_native_batch_norm_legit",
        "_native_batch_norm_legit_no_stats",
    )

    assert "_native_batch_norm_legit.no_stats" not in gaps

    axes = _axes_for("_native_batch_norm_legit_no_stats")
    assert axes["weight"]["coverage"] == "covered"
    assert axes["bias"]["coverage"] == "covered"
    assert axes["training"]["coverage"] == "legal_single_value"


def test_fft_r2c_normalization_variants_are_covered():
    axes = _axes_for("_fft_r2c")

    assert axes["dim"]["coverage"] == "covered"
    assert axes["dim"]["covered_states"] == ["all_valid_axes"]
    assert "internal assert" in axes["dim"]["platform_gate"]
    assert axes["normalization"]["coverage"] == "covered"
    assert axes["normalization"]["covered_states"] == [
        "backward",
        "forward",
        "ortho",
    ]


def test_output_size_shape_policy_axes_are_visible():
    for op_name in (
        "adaptive_avg_pool1d",
        "adaptive_avg_pool2d",
        "_adaptive_avg_pool2d",
        "_adaptive_avg_pool3d",
    ):
        axes = _axes_for(op_name)
        assert axes["output_size"]["coverage"] == "covered"
        assert axes["output_size"]["covered_states"] == [
            "representative_legal_values"
        ]

    for op_name in (
        "col2im",
        "upsample_nearest2d",
        "upsample_bilinear2d",
    ):
        axes = _axes_for(op_name)
        assert axes["output_size"]["coverage"] in {
            "covered",
            "parameterized_single_family",
        }


def test_view_dtype_overload_is_represented():
    missing = _unrepresented_value_overloads("view", "view_dtype")

    assert "view.dtype" not in missing
    assert _variant_states("view_dtype", "dtype") == {"int32_same_itemsize"}
    assert registry.OPS["view_dtype"]["output_specs"][0].dtype == "int32"


def test_full_variant_audit_has_no_registry_gaps_or_parameterized_placeholders():
    report = audit.build_report()

    assert report["summary"]["gap_ops"] == []
    assert report["summary"]["overload_scope"]["value_contract_unrepresented_count"] == 0
    assert "parameterized_single_family" not in report["summary"]["status_counts"]
    assert "missing" not in report["summary"]["coverage_counts"]
    assert "partial" not in report["summary"]["coverage_counts"]


def test_variant_audit_markdown_and_json_are_serializable(tmp_path):
    report = audit.build_report(ops=["linear", "convolution_backward"])
    out_md = tmp_path / "audit.md"
    audit.write_markdown(report, out_md)
    text = out_md.read_text()

    assert "ATen Variant Coverage Audit" in text
    assert report["summary"]["gap_ops"] == []
    assert "| `convolution_backward` |" not in text
    assert "`linear`" not in text
    json.dumps(report)


def test_checked_in_variant_audit_artifacts_are_current(tmp_path):
    report = audit.build_report()

    checked_json = json.loads((ROOT / "aten_variant_coverage.json").read_text())
    assert checked_json == report

    out_md = tmp_path / "ATEN_VARIANT_COVERAGE.md"
    audit.write_markdown(report, out_md)
    assert (ROOT / "docs/ATEN_VARIANT_COVERAGE.md").read_text() == out_md.read_text()


# Explicit axis/state expectations retain ordered list versus set/subset contracts.
BOOLEAN = ["false", "true"]
OPTIONAL = ["absent", "present"]
LEGAL = ["representative_legal_values"]
AXES = ["all_valid_axes", "negative_axis_aliases"]
NUMERIC = ["parameterized_numeric_values"]


@pytest.mark.parametrize(("op", "expected"), [
    ('_cdist_forward', {
        'compute_mode': ('covered', ['absent', 'mode_0', 'mode_1', 'mode_2']),
    }),
    ('_embedding_bag', {
        'include_last_offset': ('covered', BOOLEAN),
        'mode': ('covered', ['max', 'mean', 'sum']),
        'padding_idx': ('covered', None),
        'per_sample_weights': ('covered', OPTIONAL),
        'scale_grad_by_freq': ('covered', BOOLEAN),
        'sparse': ('covered', BOOLEAN),
    }),
    ('_foreach_copy', {
        'self': ('covered', ['three_tensors']),
        'src': ('covered', ['three_tensors']),
    }),
    ('_fused_rms_norm', {
        'eps': ('covered', None),
        'normalized_shape': ('covered', None),
        'weight': ('covered', OPTIONAL),
    }),
    ('_fused_rms_norm_backward', {
        'normalized_shape': ('covered', None),
        'output_mask': ('covered', ['mask_00', 'mask_01', 'mask_10', 'mask_11']),
        'weight': ('covered', OPTIONAL),
    }),
    ('_log_softmax', {
        'dim': ('covered', AXES),
        'half_to_float': ('covered', BOOLEAN),
    }),
    ('_log_softmax_backward_data', {
        'dim': ('covered', AXES),
    }),
    ('_softmax', {
        'dim': ('covered', AXES),
        'half_to_float': ('covered', BOOLEAN),
    }),
    ('_unsafe_view', {
        'size': ('covered', LEGAL),
    }),
    ('add_scalar', {
        'other': ('covered', None),
    }),
    ('addcmul', {
        'value': ('covered', None),
    }),
    ('arange', {
        'end': ('covered', LEGAL),
        'start': ('covered', None),
        'step': ('covered', None),
    }),
    ('as_strided', {
        'size': ('covered', LEGAL),
        'storage_offset': ('covered', OPTIONAL),
        'stride': ('covered', LEGAL),
    }),
    ('avg_pool1d', {
        'ceil_mode': ('covered', BOOLEAN),
        'count_include_pad': ('covered', BOOLEAN),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('avg_pool2d', {
        'ceil_mode': ('covered', BOOLEAN),
        'count_include_pad': ('covered', BOOLEAN),
        'divisor_override': ('covered', OPTIONAL),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('avg_pool2d_backward', {
        'ceil_mode': ('covered', BOOLEAN),
        'count_include_pad': ('covered', BOOLEAN),
        'divisor_override': ('covered', OPTIONAL),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('avg_pool3d', {
        'ceil_mode': ('covered', BOOLEAN),
        'count_include_pad': ('covered', BOOLEAN),
        'divisor_override': ('covered', OPTIONAL),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('cat', {
        'dim': ('covered', AXES),
        'tensors': ('covered', ['three_tensors', 'two_tensors']),
    }),
    ('clamp', {
        'max': ('covered', None),
        'min': ('covered', None),
    }),
    ('col2im', {
        'dilation': ('covered', LEGAL),
        'kernel_size': ('covered', LEGAL),
        'output_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('constant_pad_nd', {
        'pad': ('covered', LEGAL),
        'value': ('covered', NUMERIC),
    }),
    ('convolution', {
        'bias': ('covered', OPTIONAL),
        'dilation': ('covered', None),
        'groups': ('covered', None),
        'output_padding': ('covered', None),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
        'transposed': ('covered', BOOLEAN),
    }),
    ('convolution_backward', {
        'bias_sizes': ('covered', LEGAL),
        'dilation': ('covered', None),
        'groups': ('covered', None),
        'output_mask': ('covered', ['mask_000', 'mask_001', 'mask_010', 'mask_011', 'mask_100', 'mask_101', 'mask_110', 'mask_111']),
        'output_padding': ('covered', None),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
        'transposed': ('covered', BOOLEAN),
    }),
    ('cumprod', {
        'dim': ('covered', AXES),
    }),
    ('cumsum', {
        'dim': ('covered', AXES),
    }),
    ('diagonal', {
        'dim1': ('covered', AXES),
        'dim2': ('covered', AXES),
        'offset': ('covered', LEGAL),
    }),
    ('embedding', {
        'padding_idx': ('covered', None),
        'scale_grad_by_freq': ('covered', BOOLEAN),
        'sparse': ('covered', BOOLEAN),
    }),
    ('embedding_dense_backward', {
        'num_weights': ('covered', LEGAL),
        'padding_idx': ('covered', None),
        'scale_grad_by_freq': ('covered', BOOLEAN),
    }),
    ('empty', {
        'size': ('covered', LEGAL),
    }),
    ('empty_strided', {
        'size': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('expand', {
        'implicit': ('covered', BOOLEAN),
        'size': ('covered', LEGAL),
    }),
    ('eye', {
        'n': ('covered', LEGAL),
    }),
    ('flip', {
        'dims': ('covered', AXES),
    }),
    ('full', {
        'size': ('covered', LEGAL),
    }),
    ('gather', {
        'dim': ('covered', AXES),
    }),
    ('gelu', {
        'approximate': ('covered', ['none', 'tanh']),
    }),
    ('gelu_backward', {
        'approximate': ('covered', ['none', 'tanh']),
    }),
    ('index', {
        'indices': ('covered', ['first_dim_tensor', 'paired_tensor_indices', 'second_dim_tensor_with_none']),
    }),
    ('index_add', {
        'dim': ('covered', AXES),
    }),
    ('index_put', {
        'indices': ('covered', ['first_dim_tensor', 'paired_tensor_indices', 'second_dim_tensor_with_none']),
    }),
    ('index_select', {
        'dim': ('covered', AXES),
    }),
    ('linalg_vector_norm', {
        'dim': ('covered', AXES),
        'keepdim': ('covered', BOOLEAN),
    }),
    ('linear', {
        'bias': ('covered', OPTIONAL),
    }),
    ('linspace', {
        'end': ('covered', None),
        'start': ('covered', None),
        'steps': ('covered', LEGAL),
    }),
    ('max_pool2d', {
        'ceil_mode': ('covered', BOOLEAN),
        'dilation': ('covered', None),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('max_pool2d_with_indices', {
        'ceil_mode': ('covered', BOOLEAN),
        'dilation': ('covered', None),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('max_pool2d_with_indices_backward', {
        'ceil_mode': ('covered', BOOLEAN),
        'dilation': ('covered', None),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('max_pool3d_with_indices', {
        'ceil_mode': ('covered', BOOLEAN),
        'dilation': ('covered', None),
        'kernel_size': ('covered', LEGAL),
        'padding': ('covered', LEGAL),
        'stride': ('covered', LEGAL),
    }),
    ('mul_scalar', {
        'other': ('covered', None),
    }),
    ('nan_to_num', {
        'nan': ('covered', OPTIONAL),
        'neginf': ('covered', OPTIONAL),
        'posinf': ('covered', OPTIONAL),
    }),
    ('native_batch_norm', {
        'bias': ('covered', OPTIONAL),
        'eps': ('covered', NUMERIC),
        'momentum': ('covered', NUMERIC),
        'running_mean': ('covered', OPTIONAL),
        'running_var': ('covered', OPTIONAL),
        'training': ('covered', BOOLEAN),
        'weight': ('covered', OPTIONAL),
    }),
    ('native_dropout', {
        'p': ('covered', NUMERIC),
        'train': ('covered', ['false', 'none', 'true']),
    }),
    ('native_dropout_backward', {
        'scale': ('covered', None),
    }),
    ('native_group_norm', {
        'C': ('covered', LEGAL),
        'HxW': ('covered', LEGAL),
        'N': ('covered', LEGAL),
        'bias': ('covered', OPTIONAL),
        'eps': ('covered', None),
        'group': ('covered', LEGAL),
        'weight': ('covered', OPTIONAL),
    }),
    ('native_group_norm_backward', {
        'C': ('covered', LEGAL),
        'HxW': ('covered', LEGAL),
        'N': ('covered', LEGAL),
        'group': ('covered', LEGAL),
        'output_mask': ('covered', ['mask_000', 'mask_001', 'mask_010', 'mask_011', 'mask_100', 'mask_101', 'mask_110', 'mask_111']),
        'weight': ('covered', OPTIONAL),
    }),
    ('native_layer_norm', {
        'bias': ('covered', OPTIONAL),
        'eps': ('covered', None),
        'normalized_shape': ('covered', None),
        'weight': ('covered', OPTIONAL),
    }),
    ('native_layer_norm_backward', {
        'bias': ('covered', OPTIONAL),
        'normalized_shape': ('covered', None),
        'output_mask': ('covered', ['mask_000', 'mask_001', 'mask_010', 'mask_011', 'mask_100', 'mask_101', 'mask_110', 'mask_111']),
        'weight': ('covered', OPTIONAL),
    }),
    ('nll_loss_backward', {
        'ignore_index': ('covered', ['active', 'inactive']),
        'reduction': ('covered', ['mean', 'none', 'sum']),
        'weight': ('covered', OPTIONAL),
    }),
    ('nll_loss_forward', {
        'ignore_index': ('covered', ['active', 'inactive']),
        'reduction': ('covered', ['mean', 'none', 'sum']),
        'weight': ('covered', OPTIONAL),
    }),
    ('ones', {
        'size': ('covered', LEGAL),
    }),
    ('permute', {
        'dims': ('covered', AXES),
    }),
    ('rand', {
        'size': ('covered', LEGAL),
    }),
    ('randn', {
        'size': ('covered', LEGAL),
    }),
    ('randperm', {
        'n': ('covered', LEGAL),
    }),
    ('reflection_pad1d', {
        'padding': ('covered', LEGAL),
    }),
    ('reflection_pad2d', {
        'padding': ('covered', LEGAL),
    }),
    ('reflection_pad3d', {
        'padding': ('covered', LEGAL),
    }),
    ('repeat', {
        'repeats': ('covered', LEGAL),
    }),
    ('replication_pad2d', {
        'padding': ('covered', LEGAL),
    }),
    ('replication_pad3d', {
        'padding': ('covered', LEGAL),
    }),
    ('reshape', {
        'shape': ('covered', LEGAL),
    }),
    ('roll', {
        'dims': ('covered', ['all_valid_axes', 'flattened_all_dims', 'negative_axis_aliases']),
        'shifts': ('covered', LEGAL),
    }),
    ('scalar_tensor', {
        's': ('covered', None),
    }),
    ('scaled_dot_product_attention', {
        'dropout_p': ('covered', None),
    }),
    ('scatter', {
        'dim': ('covered', AXES),
    }),
    ('scatter_add', {
        'dim': ('covered', AXES),
    }),
    ('scatter_reduce', {
        'dim': ('covered', AXES),
        'include_self': ('covered', BOOLEAN),
        'reduce': ('covered', ['amax', 'amin', 'mean', 'prod', 'sum']),
    }),
    ('select_backward', {
        'dim': ('covered', AXES),
        'index': ('covered', LEGAL),
        'input_sizes': ('covered', LEGAL),
    }),
    ('slice_backward', {
        'dim': ('covered', AXES),
        'end': ('covered', LEGAL),
        'input_sizes': ('covered', LEGAL),
        'start': ('covered', LEGAL),
    }),
    ('sort', {
        'descending': ('covered', BOOLEAN),
        'dim': ('covered', AXES),
    }),
    ('split', {
        'dim': ('covered', AXES),
        'split_size': ('covered', LEGAL),
    }),
    ('split_list', {
        'dim': ('covered', AXES),
        'split_sizes': ('covered', LEGAL),
    }),
    ('split_with_sizes', {
        'dim': ('covered', AXES),
        'split_sizes': ('covered', LEGAL),
    }),
    ('squeeze', {
        'dim': ('covered', None),
    }),
    ('stack', {
        'dim': ('covered', AXES),
        'tensors': ('covered', ['three_tensors', 'two_tensors']),
    }),
    ('topk', {
        'dim': ('covered', AXES),
        'k': ('covered', LEGAL),
        'largest': ('covered', BOOLEAN),
        'sorted': ('covered', BOOLEAN),
    }),
    ('transpose', {
        'dim0': ('covered', AXES),
        'dim1': ('covered', AXES),
    }),
    ('unbind', {
        'dim': ('covered', AXES),
    }),
    ('upsample_bilinear2d', {
        'align_corners': ('covered', BOOLEAN),
        'scale_factors': ('covered', OPTIONAL),
    }),
    ('upsample_nearest2d', {
        'scale_factors': ('covered', OPTIONAL),
    }),
    ('var', {
        'correction': ('covered', ['0', '1']),
        'dim': ('covered', None),
    }),
    ('zeros', {
        'size': ('covered', LEGAL),
    }),
])
def test_axis_contract(op, expected):
    axes = _axes_for(op)
    for argument, (coverage, states) in expected.items():
        if coverage is not None:
            assert axes[argument]["coverage"] == coverage
        if states is not None:
            assert axes[argument]["covered_states"] == states


@pytest.mark.parametrize(("op", "argument", "expected"), [
    ('native_layer_norm', 'normalized_shape', {'representative_legal_values'}),
    ('_fused_rms_norm', 'normalized_shape', {'representative_legal_values'}),
    ('_fused_rms_norm_backward', 'normalized_shape', {'representative_legal_values'}),
    ('native_layer_norm_backward', 'normalized_shape', {'representative_legal_values'}),
    ('var', 'dim', {'absent', 'all_valid_axes', 'negative_axis_aliases'}),
    ('embedding', 'padding_idx', {'representative_legal_values'}),
    ('embedding_dense_backward', 'padding_idx', {'representative_legal_values'}),
    ('_embedding_bag', 'padding_idx', {'representative_legal_values'}),
    ('clamp', 'min',
     {'absent', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_scalar_tensor', 'present', 'same_shape'}),
    ('clamp', 'max',
     {'absent', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_scalar_tensor', 'present', 'same_shape'}),
    ('convolution', 'dilation', {'representative_legal_values'}),
    ('convolution', 'output_padding', {'representative_legal_values'}),
    ('convolution', 'groups', {'representative_legal_values'}),
    ('convolution_backward', 'dilation', {'representative_legal_values'}),
    ('convolution_backward', 'output_padding', {'representative_legal_values'}),
    ('convolution_backward', 'groups', {'representative_legal_values'}),
    ('max_pool2d', 'dilation', {'representative_legal_values'}),
    ('max_pool2d_with_indices', 'dilation', {'representative_legal_values'}),
    ('max_pool3d_with_indices', 'dilation', {'representative_legal_values'}),
    ('max_pool2d_with_indices_backward', 'dilation', {'representative_legal_values'}),
    ('scaled_dot_product_attention', 'dropout_p', {'parameterized_numeric_values'}),
])
def test_axis_contains(op, argument, expected):
    assert expected <= set(_axes_for(op)[argument]["covered_states"])


@pytest.mark.parametrize(("op", "argument", "expected"), [
    ('linear', 'input', {'rank_1', 'rank_2', 'rank_3', 'rank_4'}),
    ('index_put', 'values',
     {'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_tensor', 'exact_shape'}),
    ('index_put', 'values', {'broadcast_scalar_keepdim'}),
    ('where', 'condition',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('where', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('where', 'other',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('addcmul', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('addcmul', 'tensor1',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('addcmul', 'tensor2',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('addcdiv', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('addcdiv', 'tensor1',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('addcdiv', 'tensor2',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('lerp', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('lerp', 'end',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('lerp', 'weight',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('masked_fill', 'mask',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('masked_scatter', 'mask',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('addmm', 'self',
     {'broadcast_all_keepdim', 'broadcast_columns', 'broadcast_columns_keepdim', 'broadcast_rows_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('baddbmm', 'self',
     {'broadcast_all_keepdim', 'broadcast_batch_cols_keepdim', 'broadcast_batch_keepdim', 'broadcast_batch_rows_keepdim', 'broadcast_cols_keepdim', 'broadcast_columns', 'broadcast_columns_keepdim', 'broadcast_matrix', 'broadcast_rows_cols_keepdim', 'broadcast_rows_keepdim', 'broadcast_rows_keepdim_squeezed', 'broadcast_scalar_tensor', 'same_shape'}),
    ('threshold_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('threshold_backward', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('gelu_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('gelu_backward', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('silu_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('silu_backward', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('sigmoid_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('sigmoid_backward', 'output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('tanh_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('tanh_backward', 'output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('leaky_relu_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('leaky_relu_backward', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('hardtanh_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('hardtanh_backward', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('mse_loss', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('mse_loss', 'target',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('mse_loss_backward', 'grad_output',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('mse_loss_backward', 'self',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('mse_loss_backward', 'target',
     {'broadcast_all_keepdim', 'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_last_dim_keepdim', 'broadcast_scalar_keepdim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('_softmax', 'self', {'float16'}),
    ('_log_softmax', 'self', {'float16'}),
    ('clamp', 'self',
     {'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('clamp', 'min',
     {'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('clamp', 'max',
     {'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('clamp_min', 'self',
     {'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('clamp_min', 'min',
     {'broadcast_first_dim_keepdim', 'broadcast_last_dim', 'broadcast_scalar_tensor', 'same_shape'}),
    ('_cdist_forward', 'x1', {'batch_full', 'broadcast_batch_keepdim'}),
    ('_cdist_forward', 'x2', {'batch_full', 'broadcast_batch_keepdim'}),
])
def test_variant_contains(op, argument, expected):
    assert expected <= _variant_states(op, argument)


@pytest.mark.parametrize(("op", "argument", "expected"), [
    ('squeeze', 'dim', {'absent', 'all_valid_axes', 'multiple_axes', 'negative_axis_aliases'}),
])
def test_axis_set_equal(op, argument, expected):
    assert set(_axes_for(op)[argument]["covered_states"]) == expected
