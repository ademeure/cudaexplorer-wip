"""kbox batch: run registry or file-based KernelBox tests.

    kbox batch examples/dev/
    kbox batch --registry kernelbox.ref_kernels.registry --seeds 100 --sizes

Registry mode (multi-seed, shape-fuzzed) is the authoritative aten reference-kernel path."""
import argparse
import itertools
import sys
import os
import time


def _verify(result, expected, atol, rtol=1e-5, inputs=None):
    """NaN/inf-aware comparison -> (ok, message). NaN positions must match exactly and inf
    positions in sign, at any tolerance; magnitudes are checked over finite-both positions only
    (with inf left in, inf-inf = NaN made the max check vacuous). Runs in float64 when expected
    is float64, else float32. With ``inputs`` a failure names the input values at its position."""
    import torch
    if not isinstance(result, (list, tuple)):
        result = [result]
    if not isinstance(expected, (list, tuple)):
        expected = [expected]
    if len(result) != len(expected):
        return False, f"output count mismatch: {len(result)} vs {len(expected)}"
    for i, (r, e) in enumerate(zip(result, expected)):
        if not isinstance(r, torch.Tensor) or not isinstance(e, torch.Tensor):
            continue
        if r.dtype != e.dtype:
            r = r.to(e.dtype)
        cmp_dtype = (torch.float64 if e.dtype == torch.float64
                     else torch.float32)
        rf, ef = r.to(cmp_dtype).flatten(), e.to(cmp_dtype).flatten()
        if rf.shape != ef.shape:
            if rf.numel() >= ef.numel():
                rf = rf[:ef.numel()]
            else:
                return False, (
                    f"[{i}] shape {tuple(rf.shape)}!={tuple(ef.shape)}")
        nan_r, nan_e = torch.isnan(rf), torch.isnan(ef)
        nan_mm = nan_r != nan_e
        inf_r, inf_e = torch.isinf(rf), torch.isinf(ef)
        matching_inf = inf_r & inf_e & (torch.sign(rf) == torch.sign(ef))
        inf_mm = (inf_r | inf_e) & ~matching_inf & ~nan_mm

        fail_idx = None
        if nan_mm.any():
            fail_idx = nan_mm.nonzero(as_tuple=True)[0][0].item()
            msg = f"[{i}] NaN@{fail_idx} got={rf[fail_idx]:.6e} exp={ef[fail_idx]:.6e}"
        elif inf_mm.any():
            fail_idx = inf_mm.nonzero(as_tuple=True)[0][0].item()
            msg = f"[{i}] Inf@{fail_idx} got={rf[fail_idx]:.6e} exp={ef[fail_idx]:.6e}"
        else:
            # Finite-both positions only: NaN/inf were matched above.
            mask = ~(nan_r | nan_e | inf_r | inf_e)
            if mask.any():
                diff = (rf[mask] - ef[mask]).abs()
                allowed = atol + rtol * ef[mask].abs()
                excess = diff - allowed
                if excess.max().item() > 0:
                    rel_idx = excess.argmax().item()
                    fail_idx = mask.nonzero(as_tuple=True)[0][rel_idx].item()
                    msg = (
                        f"[{i}] err={diff[rel_idx].item():.6e} "
                        f"@{fail_idx} got={rf[fail_idx]:.6e} "
                        f"exp={ef[fail_idx]:.6e} "
                        f"(atol={atol}, rtol={rtol})"
                    )

        if fail_idx is not None:
            if inputs:
                inp_vals = []
                for j, inp in enumerate(inputs):
                    if isinstance(inp, torch.Tensor) and inp.numel() > fail_idx:
                        inp_vals.append(f"in{j}={inp.flatten()[fail_idx].item():.6e}")
                if inp_vals:
                    msg += f" inputs=[{', '.join(inp_vals)}]"
            return False, msg
    return True, "ok"


# Registry mode: fast, multi-seed, shape-fuzzed.

def _write_manifest(args, rows, meta):
    """Write the executed-variant gate manifest (JSON and CSV): one row per op with
    variant count, cases run, pass/fail and first failure, stamped with registry,
    precision, git sha and time."""
    import csv
    import json

    path = args.manifest
    # Not-applicable skips also go in meta, so no reader misses them.
    meta = dict(meta)
    meta["variants_skipped_not_applicable"] = sum(
        len(row.get("variants_skipped_not_applicable") or {}) for row in rows)
    payload = {"meta": meta, "ops": rows}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    csv_path = path[:-5] + ".csv" if path.endswith(".json") else path + ".csv"
    cols = ["op", "variant_count", "cases_run", "used_semantic_cases",
            "status", "first_fail", "variants_skipped_not_applicable"]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            out = {c: row.get(c, "") for c in cols}
            out["variants_skipped_not_applicable"] = "+".join(
                sorted(row.get("variants_skipped_not_applicable") or {}))
            w.writerow(out)
    skipped_note = (f", {meta['variants_skipped_not_applicable']} variant(s) "
                    f"skipped-not-applicable"
                    if meta["variants_skipped_not_applicable"] else "")
    print(f"\nManifest: {meta['passed']}/{meta['ops']} ops pass "
          f"(precision={meta['precision']}, git={meta['git_sha'][:12] or '?'}"
          f"{skipped_note}) "
          f"-> {path} + {csv_path}")


def _cast_inputs(inputs, dtype):
    """Cast floating-point inputs to dtype (the f64/bf16 precision gate)."""
    import torch

    def _c(t):
        return t.to(dtype) if torch.is_tensor(t) and t.is_floating_point() else t
    if isinstance(inputs, (list, tuple)):
        return type(inputs)(_c(t) for t in inputs)
    return _c(inputs)


# The registry's budgets were measured on f32 kernels, so an "f64" kernel computing in f32 passes
# them easily. Genuine f64 error scales by eps64/eps32 ~ 1.9e-9; 1e-5 leaves genuine f64 kernels ~4
# orders of headroom while f32-internal compute overshoots by ~5 (torchgraph/docs/REGISTRY_GATE.md).
_F64_TIGHTEN = 1e-5


def _f64_tolerance_override(op, key):
    """An explicit per-op f64 tolerance (op[key] or its validation_overrides), used verbatim,
    for ops whose f64 error does not scale with eps."""
    if key in op:
        return op[key]
    overrides = op.get("validation_overrides")
    if isinstance(overrides, dict) and key in overrides:
        return overrides[key]
    return None


def _gate_tolerances(op, seed, precision="fp32"):
    """Per-case tolerance, as the deployed MCP eval: the loose fuzz budget only for the seed-0
    special-value case, the tight base budget elsewhere (fuzz_atol everywhere left matmuls
    ungated). Under f64 the budgets shrink by _F64_TIGHTEN unless the op declares f64_atol,
    f64_rtol, f64_fuzz_atol or f64_fuzz_rtol."""
    if seed == 0:
        atol = op.get('fuzz_atol', op['atol'])
        rtol = op.get('fuzz_rtol', op.get('rtol', 1e-5))
    else:
        atol = op['atol']
        rtol = op.get('rtol', 1e-5)
    if rtol is None:
        rtol = 1e-5
    if precision == "bf16":  # bf16 round-trip needs a looser bar
        atol = max(atol, 2e-2)
        rtol = max(rtol, 2e-2)
    elif precision == "f64":
        a_key, r_key = (("f64_fuzz_atol", "f64_fuzz_rtol") if seed == 0
                        else ("f64_atol", "f64_rtol"))
        o_atol = _f64_tolerance_override(op, a_key)
        o_rtol = _f64_tolerance_override(op, r_key)
        atol = o_atol if o_atol is not None else atol * _F64_TIGHTEN
        rtol = o_rtol if o_rtol is not None else rtol * _F64_TIGHTEN
    return atol, rtol


def _fuzz_case_tolerances(op, label, precision="fp32"):
    """Tolerance for a --fuzz variant by label, as the deployed eval: ``rand_N`` (plain randn)
    gates tight; only ``fuzz_N``/``safe_N`` special-value variants get the fuzz budget."""
    seed = 1 if str(label).startswith("rand_") else 0
    return _gate_tolerances(op, seed, precision)


def _run_adversarial_cases(cases, ref_fn, run_case, tol_for, prefix, with_inputs):
    """Run each (label, variant) case against the reference until the first failure -> (ok,
    fail_msg, n_passed). ``tol_for(label)`` resolves inside the try, before the run, keeping the
    exception order; ``with_inputs`` keeps file mode's FAIL text unchanged."""
    n = 0
    for label, variant in cases:
        try:
            atol, rtol = tol_for(label)
            expected = ref_fn(variant)
            result = run_case(variant)
            v_ok, v_msg = _verify(result, expected, atol, rtol,
                                  inputs=variant if with_inputs else None)
            if not v_ok:
                return False, f"{prefix}{label}: {v_msg}", n
            n += 1
        except Exception as e:
            return False, f"{prefix}{label}: {e}", n
    return True, "", n


def _apply_precision_to_state(state, precision):
    """Rewrite float32-pinned output specs to float64 under f64: the spec dtype wins over the
    input's, so an f64 kernel would overrun a half-size buffer and read back garbage."""
    if precision != "f64":
        return state
    outs = state.get("outputs")
    if isinstance(outs, (list, tuple)):
        state["outputs"] = [
            s.replace("float32", "float64") if isinstance(s, str) else s
            for s in outs]
    return state


def _run_registry(args):
    """Run all ops from the registry with multi-seed + shape fuzzing."""
    import torch
    from kernelbox.dev import KernelSession

    # Validate the dotted name before it becomes a path: ``--registry=../../etc/`` would put /etc
    # on sys.path and let shadow modules import.
    import re
    _dotted = args.registry
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*"
                        r"(\.[A-Za-z_][A-Za-z0-9_]*)*", _dotted):
        raise SystemExit(
            f"--registry must be a valid Python dotted module "
            f"name (letters/digits/underscores, dot-separated); "
            f"got {_dotted!r}")

    # Only the dir containing the top-level package goes on sys.path: package-internal dirs make
    # internal modules importable top-level (torch_graph/triton.py shadowing triton).
    root = os.path.abspath(_dotted.replace('.', '/'))
    for _ in _dotted.split('.'):
        root = os.path.dirname(root)
    if root not in sys.path:
        sys.path.insert(0, root)

    # Also try the directory form.
    registry_parts = _dotted.rsplit('.', 1)
    if len(registry_parts) == 2:
        pkg_path = registry_parts[0].replace('.', '/')
        for parent in ['.', '..', '../..']:
            full = os.path.abspath(os.path.join(parent, pkg_path))
            if os.path.isdir(full):
                sys.path.insert(0, os.path.abspath(parent))
                break

    import importlib
    reg = importlib.import_module(_dotted)
    OPS = reg.OPS

    COPY_BODY = 'out0[i] = in0[i]'
    all_ops = sorted(OPS.keys())
    if args.filter:
        all_ops = [n for n in all_ops if args.filter in n]

    real_ops = [n for n in all_ops if COPY_BODY not in OPS[n]['kernel']]
    copy_ops = [n for n in all_ops if COPY_BODY in OPS[n]['kernel']]

    use_fuzz = args.fuzz > 0
    if use_fuzz:
        from kernelbox.fuzz import fuzz_inputs
    use_probe = args.probe
    if use_probe:
        from kernelbox.probe import (probe_inputs, probe_elements,
                                     map_dependencies, format_depmap)
    import random as _random
    seeds = list(range(args.seeds))
    # Fresh seeds per run, so kernels cannot be tuned to a fixed input set.
    if args.random_seeds > 0:
        rng = _random.SystemRandom()
        seeds.extend(
            rng.randint(10_000_000, 2**31 - 1)
            for _ in range(args.random_seeds))
    extra_sizes = [16, 128, 4096] if args.sizes else []

    precision = getattr(args, "precision", "fp32")
    if precision != "fp32":
        # f64/bf16 reuse base inputs via the hidden module's precision overrides; the generic
        # fuzz/probe/size paths would feed them f32, so only exact cases and the seed path run.
        use_fuzz = False
        use_probe = False
        extra_sizes = []

    # reference kernels, not user builds: IEEE on purpose (math="ieee"), as ATen computes
    # without fast math and the per-op tolerances were measured that way
    print("kbox batch: registry reference kernels compile IEEE (no fast math)",
          file=sys.stderr)
    s = KernelSession(kernel_source='extern "C" __global__ void _d(float *x, unsigned int n) {}',
                      math="ieee")

    def reconfigure_session(session, state):
        kernel_source = state["kernel_source"]
        config = {
            "outputs": state.get("outputs", 1),
            "grid": state.get("grid"),
            "block": state.get("block"),
            "smem": state.get("smem"),
        }
        defines = state.get("defines")
        needs_fresh_session = (
            isinstance(kernel_source, (list, tuple))
            or defines is not None
            or getattr(session, "_kbox_batch_multi_source", False)
        )
        if needs_fresh_session:
            session.close()
            session = KernelSession(
                kernel_source=kernel_source,
                defines=defines,
                math="ieee",            # a reference kernel: IEEE, as above
                **config,
            )
            session._kbox_batch_multi_source = (
                isinstance(kernel_source, (list, tuple))
                or defines is not None
            )
            return session
        session.reconfigure(kernel_source=kernel_source, **config)
        session._kbox_batch_multi_source = False
        return session

    passed = failed = skipped = 0
    size_fuzz_skips = 0  # non-fatal, but surfaced so regressions are visible
    failures = []
    manifest_rows = []  # per-op gate record (op, variant_count, cases_run, pass, ...)
    depmaps = {}
    total_tests = 0
    t0 = time.time()

    for name in real_ops:
        op = OPS[name]
        ok = True
        n_tested = 0
        fail_msg = ""
        used_semantic_cases = False
        # Variants not applicable at this precision (registry_f64 drops matmul
        # ``*_out_dtype_float32``) are skipped loudly: a SKIP line each and a manifest field.
        skip_variants = dict(op.get("skip_variants") or {})
        skipped_variants = {}  # tag -> reason, for the manifest row

        state = _apply_precision_to_state(reg.get_kbox_state(name), precision)
        try:
            s = reconfigure_session(s, state)
        except Exception as e:
            failed += 1
            failures.append((name, f"reconfigure: {e}"))
            print(f"FAIL {name}: reconfigure: {e}", flush=True)
            continue

        if use_fuzz:
            d = dict(op['dims'])
            baseline_inputs = op['inputs'](d, 1)
            ref_fn = op['aten']
            # rand_N gates tight; only special-value variants get
            # fuzz_atol (_fuzz_case_tolerances).
            f_ok, f_msg, f_n = _run_adversarial_cases(
                fuzz_inputs(baseline_inputs, seeds=args.fuzz),
                ref_fn,
                lambda v: reg.dispatch(name, v, s, d),
                lambda label: _fuzz_case_tolerances(op, label, precision),
                prefix="",
                with_inputs=True,
            )
            n_tested += f_n
            if not f_ok:
                ok = False
                fail_msg = f_msg
        else:
            semantic_cases = None
            if op.get("semantic_variants"):
                try:
                    from kernelbox.ref_kernels.aten_tasks import (
                        HIDDEN_PREFIX,
                        load_module,
                    )
                    hidden = load_module(HIDDEN_PREFIX + name)
                    cases = list(getattr(hidden, "exact_cases", ()) or ())
                    if cases:
                        semantic_cases = (hidden, cases)
                except Exception as e:
                    ok = False
                    fail_msg = f"semantic exact case setup: {e}"

            if semantic_cases is not None:
                used_semantic_cases = True
                hidden, cases = semantic_cases
                if precision != "fp32":
                    # Activates the hidden module's _f64_inputs /
                    # _bf16_inputs and matching reference.
                    try:
                        hidden._validation_overrides = {"precision": precision}
                    except Exception:
                        pass
                for case in cases:
                    tag = case.get("variant")
                    if tag in skip_variants:
                        if tag not in skipped_variants:
                            skipped_variants[tag] = skip_variants[tag]
                            print(f"  SKIP {name}[{tag}] (not applicable at "
                                  f"precision={precision}): "
                                  f"{skip_variants[tag]}", flush=True)
                        continue
                    try:
                        shape = tuple(int(value) for value in case["shape"])
                        seed = int(case["seed"])
                        label = case.get("label") or (
                            f"variant={case.get('variant')} "
                            f"shape={list(shape)} seed={seed}")
                        case_atol, case_rtol = _gate_tolerances(
                            op, seed, precision)
                        inputs = hidden.inputs(shape, seed, case)
                        expected = hidden.expected(inputs)
                        d = hidden.launch_context(inputs)
                        result = reg.dispatch(name, inputs, s, d)
                        v_ok, v_msg = _verify(
                            result, expected, case_atol, case_rtol,
                            inputs=inputs)
                        if not v_ok:
                            ok = False
                            fail_msg = f"{label}: {v_msg}"
                            if os.environ.get("KBOX_GATE_DEBUG"):
                                def _sl(x):
                                    x = x[0] if isinstance(x, (list, tuple)) else x
                                    return (x.flatten()[12:22].tolist()
                                            if torch.is_tensor(x) else x)
                                print(f"  DBG {name}/{label} d={d}\n"
                                      f"      in ={_sl(inputs)}\n"
                                      f"      got={_sl(result)}\n"
                                      f"      exp={_sl(expected)}", flush=True)
                            break
                        n_tested += 1
                    except Exception as e:
                        ok = False
                        fail_msg = f"{case.get('label', case)}: {e}"
                        break
                if ok and n_tested == 0:
                    # Zero executed coverage fails loudly.
                    ok = False
                    fail_msg = (
                        "no exact-cases executed"
                        + (f" ({len(skipped_variants)} variant(s) skipped as "
                           f"not applicable at precision={precision})"
                           if skipped_variants else ""))

            for seed in [] if semantic_cases is not None or not ok else seeds:
                try:
                    d = dict(op['dims'])
                    inputs = op['inputs'](d, seed)
                    if precision == "f64":
                        inputs = _cast_inputs(inputs, torch.float64)
                    elif precision == "bf16":
                        inputs = _cast_inputs(inputs, torch.bfloat16)
                    seed_atol, seed_rtol = _gate_tolerances(op, seed, precision)
                    expected = op['aten'](inputs)
                    result = reg.dispatch(name, inputs, s, d)
                    v_ok, v_msg = _verify(result, expected, seed_atol, seed_rtol)
                    if not v_ok:
                        ok = False
                        fail_msg = f"seed={seed}: {v_msg}"
                        break
                    n_tested += 1
                except Exception as e:
                    ok = False
                    fail_msg = f"seed={seed}: {e}"
                    break

        if ok and use_probe and not used_semantic_cases:
            d = dict(op['dims'])
            baseline_inputs = op['inputs'](d, 1)
            ref_fn = op['aten']
            # Probes gate tight, as the deployed probe path: single sentinels in normal tensors.
            probe_atol, probe_rtol = _gate_tolerances(op, 1, precision)
            all_probes = itertools.chain(
                probe_inputs(baseline_inputs),
                probe_elements(baseline_inputs),
            )
            p_ok, p_msg, p_n = _run_adversarial_cases(
                all_probes,
                ref_fn,
                lambda v: reg.dispatch(name, v, s, d),
                lambda label: (probe_atol, probe_rtol),
                prefix="probe ",
                with_inputs=True,
            )
            n_tested += p_n
            if not p_ok:
                ok = False
                fail_msg = p_msg

        # Extra sizes (seed 1, simple 1D/2D ops); custom output specs (pooling, conv) would break.
        if ok and extra_sizes and not used_semantic_cases:
            has_custom_outputs = op['outputs'] is not None
            fuzzable_keys = [k for k in op['dims'] if k in ('n',)]  # only fuzz 'n' for now
            fuzzable = fuzzable_keys if (not has_custom_outputs and fuzzable_keys) else []
            for sz in extra_sizes:
                if not fuzzable:
                    break
                try:
                    d = dict(op['dims'])
                    d[fuzzable[0]] = sz
                    inputs = op['inputs'](d, 1)
                    expected = op['aten'](inputs)

                    new_state = reg.get_kbox_state(name, dims=d)
                    s = reconfigure_session(s, new_state)
                    result = reg.dispatch(name, inputs, s, d)
                    v_ok, v_msg = _verify(result, expected, op['atol'])
                    if not v_ok:
                        ok = False
                        fail_msg = f"size={sz}: {v_msg}"
                        break
                    n_tested += 1
                except Exception as e:
                    # Non-fatal, since some ops cannot take arbitrary
                    # sizes, but logged and counted.
                    size_fuzz_skips += 1
                    print(f"  {name} size={sz} size-fuzz skipped: "
                          f"{type(e).__name__}: {e}", flush=True)

        # Dependency mapping (aten only).
        if ok and use_probe and args.depmap:
            try:
                d = dict(op['dims'])
                baseline_inputs = op['inputs'](d, 1)
                ref_fn = op['aten']
                depmap = map_dependencies(ref_fn, baseline_inputs)
                input_shapes = [t.shape for t in baseline_inputs]
                dep_str = format_depmap(depmap, input_shapes)
                depmaps[name] = (depmap, dep_str)
            except Exception as e:
                depmaps[name] = (None, f"  error: {e}")

        total_tests += n_tested
        if ok:
            passed += 1
            label = f"({n_tested})" if n_tested > 1 else ""
            print(f"PASS {name} {label}", flush=True)
        else:
            failed += 1
            failures.append((name, fail_msg))
            print(f"FAIL {name}: {fail_msg}", flush=True)
        manifest_rows.append({
            "op": name,
            "variant_count": len(op.get("semantic_variants") or ()),
            "cases_run": n_tested,
            "used_semantic_cases": used_semantic_cases,
            "status": "pass" if ok else "fail",
            "first_fail": "" if ok else fail_msg[:300],
            # Not-applicable variants at this precision ({} on the fp32 gate).
            "variants_skipped_not_applicable": skipped_variants,
        })

    skipped = len(copy_ops)

    s.close()
    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed, {skipped} placeholders "
          f"({passed+failed+skipped} ops, {total_tests} tests, {elapsed:.1f}s)")
    if size_fuzz_skips:
        print(f"Size-fuzz skips (non-fatal): {size_fuzz_skips}")
    if failures:
        print("Failed:")
        for name, msg in failures:
            print(f"  {name}: {msg}")
    if depmaps:
        print(f"\nDependency map ({len(depmaps)} ops):")
        for name in sorted(depmaps):
            _, dep_str = depmaps[name]
            print(f"  {name}:")
            for line in dep_str.split('\n'):
                print(f"  {line}")
    if getattr(args, "manifest", None):
        _write_manifest(args, manifest_rows,
                        meta={
                            "registry": _dotted,
                            "precision": precision,
                            "git_sha": getattr(args, "git_sha", "") or "",
                            "timestamp": getattr(args, "run_timestamp", "") or "",
                            "ops": passed + failed,
                            "passed": passed,
                            "failed": failed,
                            "placeholders": skipped,
                            "total_cases": total_tests,
                            "elapsed_s": round(elapsed, 1),
                            "seeds": args.seeds,
                        })
    sys.exit(1 if failed else 0)


# File mode: generic KernelBox test modules.

def _run_files(args):
    import glob
    import importlib.util
    import inspect
    import torch
    from kernelbox.dev import KernelSession

    use_fuzz = args.fuzz > 0
    if use_fuzz:
        from kernelbox.fuzz import fuzz_inputs
    use_probe = args.probe
    if use_probe:
        from kernelbox.probe import probe_inputs, probe_elements

    directory = os.path.abspath(args.directory)
    if not os.path.isdir(directory):
        print(f"Error: '{directory}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    for depth in range(4):
        parent = directory
        for _ in range(depth):
            parent = os.path.dirname(parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)

    files = sorted(glob.glob(os.path.join(directory, args.pattern)))
    if not files:
        print(f"No files matching '{args.pattern}' in {directory}")
        sys.exit(1)

    dummy_src = 'extern "C" __global__ void _dummy(float *x, unsigned int n) {}'
    # reconfigure() keeps the session's math for every test module's kernel
    session = KernelSession(kernel_source=dummy_src, math=args.math)
    print("kbox batch: test kernels compile "
          + ("IEEE (--no-fast-math)" if args.math == "ieee" else
             "with --use_fast_math (opt out: --no-fast-math)"), file=sys.stderr)

    passed = failed = skipped = 0
    failures = []
    t0 = time.time()

    for f in files:
        name = os.path.basename(f)[:-3]
        if args.filter and args.filter not in name:
            continue
        try:
            spec = importlib.util.spec_from_file_location(name, f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            init_fn = getattr(mod, "init_once", None) or getattr(mod, "init", None)
            if not init_fn:
                skipped += 1
                continue

            state = init_fn()
            if not isinstance(state, dict):
                failed += 1; failures.append((name, "bad init")); continue

            run_fn = getattr(mod, "run", None)
            if not run_fn:
                failed += 1; failures.append((name, "no run")); continue

            sig = inspect.signature(run_fn)
            needs_kernel = len(sig.parameters) >= 2

            if needs_kernel and "kernel_source" in state:
                session.reconfigure(
                    kernel_source=state["kernel_source"],
                    outputs=state.get("outputs", 1),
                    grid=state.get("grid"),
                    block=state.get("block"),
                    smem=state.get("smem"),
                )
                result = run_fn(state["inputs"], session)
            elif needs_kernel:
                skipped += 1; continue
            else:
                result = run_fn(state.get("inputs", []))

            exp = state.get("expected", [])
            if exp == "skip":
                passed += 1; print(f"PASS {name}", flush=True); continue

            ok, msg = _verify(result, exp, state.get("atol", args.atol))
            if not ok:
                failed += 1; failures.append((name, msg))
                print(f"FAIL {name}: {msg}", flush=True)
                continue

            # Probe runs only after fuzz passed; both iterators are lazy.
            ref_fn = getattr(mod, "reference", None)
            run_case = ((lambda v: run_fn(v, session)) if needs_kernel
                        else run_fn)
            checks = []
            if ref_fn and isinstance(state.get("inputs"), (list, tuple)):
                if use_fuzz:
                    checks.append(
                        ("fuzz", fuzz_inputs(state["inputs"], seeds=args.fuzz)))
                if use_probe:
                    checks.append(("probe", itertools.chain(
                        probe_inputs(state["inputs"]),
                        probe_elements(state["inputs"]),
                    )))

            extra_ok = True
            n_extra = 0
            test_atol = state.get("atol", args.atol)
            for kind, variants in checks:
                extra_ok, k_msg, k_n = _run_adversarial_cases(
                    variants,
                    ref_fn,
                    run_case,
                    lambda label: (test_atol, 1e-5),  # 1e-5 = _verify's rtol default
                    prefix=f"{kind} ",
                    with_inputs=False,
                )
                n_extra += k_n
                if not extra_ok:
                    msg = k_msg
                    break

            if extra_ok:
                total = 1 + n_extra
                label = f"({total})" if total > 1 else ""
                passed += 1; print(f"PASS {name} {label}", flush=True)
            else:
                failed += 1; failures.append((name, msg))
                print(f"FAIL {name}: {msg}", flush=True)

        except Exception as ex:
            failed += 1; failures.append((name, str(ex)[:100]))
            print(f"FAIL {name}: {ex}", flush=True)

    session.close()
    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed, {skipped} skipped "
          f"({passed+failed+skipped} total, {elapsed:.1f}s)")
    if failures:
        print("Failed:")
        for name, msg in failures:
            print(f"  {name}: {msg}")
    sys.exit(1 if failed else 0)


def main():
    p = argparse.ArgumentParser(
        prog="kbox batch",
        description="Run registry or file-based KernelBox tests.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  kbox batch outputs/kbox/                                           # file mode
  kbox batch --registry kernelbox.ref_kernels.registry      # registry mode
  kbox batch -r kernelbox.ref_kernels.registry -s 10        # 10 seeds
  kbox batch -r kernelbox.ref_kernels.registry -s 100 -S    # 100 seeds + sizes
  kbox batch -r kernelbox.ref_kernels.registry -f softmax   # filter
  kbox batch -r kernelbox.ref_kernels.registry --probe      # adversarial probing
  kbox batch -r kernelbox.ref_kernels.registry --depmap      # + dependency mapping
""",
    )
    p.add_argument("directory", nargs="?", help="Directory with KernelBox test modules (file mode)")
    p.add_argument("-r", "--registry", help="Python module path to registry.py (registry mode)")
    p.add_argument("--pattern", default="*.py", help="Glob pattern for file mode")
    p.add_argument("--atol", type=float, default=1e-5,
                   help="Absolute tolerance for verification (default: 1e-5; "
                        "registry mode uses per-op tolerances instead)")
    p.add_argument("-f", "--filter", default=None, help="Only run ops matching this substring")
    # ``--seeds=-3`` would silently run zero tests: refuse at parse time.
    def _nonneg_int(s):
        v = int(s)
        if v < 0:
            import argparse as _ap
            raise _ap.ArgumentTypeError(
                f"must be a non-negative integer, got {v}")
        return v

    p.add_argument("-s", "--seeds", type=_nonneg_int, default=1,
                   help="Seeds per op. seed=0 is special values (NaN/inf/subnormals)")
    p.add_argument("-S", "--sizes", action="store_true",
                   help="Also fuzz tensor sizes (16, 128, 4096)")
    p.add_argument("--fuzz", type=_nonneg_int, default=0, metavar="N",
                   help="Auto-fuzz with N mixed seeds + exhaustive specials "
                        "(registry: uses aten ref; file mode requires reference())")
    p.add_argument("--probe", action="store_true",
                   help="Adversarial probing: inject sentinels (nan/inf/0/1) at "
                        "strategic positions per dim, verify kernel matches aten ref")
    p.add_argument("--depmap", action="store_true",
                   help="Dependency mapping: probe aten ref to classify input->output "
                        "element dependencies per op (implies --probe for verification)")
    p.add_argument("--depth", choices=["shallow", "adversarial", "deep"],
                   default=None,
                   help="Preset: shallow (fast), adversarial (+specials+sizes), "
                        "deep (+probe+fuzz). Overrides individual flags.")
    p.add_argument("--random-seeds", type=_nonneg_int, default=2,
                   help="Extra fresh random seeds per evaluation (different every "
                        "run — prevents kernel memorization). Default: 2")
    p.add_argument("--manifest", default=None,
                   help="Registry mode: write a machine-readable per-op manifest "
                        "(JSON at this path + sibling .csv) — the repeatable "
                        "executed-variant gate record).")
    p.add_argument("--precision", choices=["fp32", "f64", "bf16"], default="fp32",
                   help="Validate at this precision. f64/bf16 reuse the base "
                        "inputs/refs via the hidden module's precision overrides "
                        "(point --registry at registry_f64 / a bf16 registry for "
                        "the matching kernels).")
    p.add_argument("--no-fast-math", dest="math", action="store_const", const="ieee",
                   default=None,
                   help="file mode: test kernels compile with --use_fast_math by "
                        "default; this compiles them IEEE. Registry mode's reference "
                        "kernels always compile IEEE.")
    p.add_argument("--git-sha", default="",
                   help="Stamp this git sha into the manifest meta block.")
    p.add_argument("--run-timestamp", default="",
                   help="Stamp this UTC timestamp into the manifest meta block.")
    args = p.parse_args()

    if args.depth == "shallow":
        args.seeds = max(args.seeds, 1)
    elif args.depth == "adversarial":
        args.seeds = max(args.seeds, 2)
        args.sizes = True
    elif args.depth == "deep":
        args.seeds = max(args.seeds, 2)
        args.sizes = True
        args.probe = True
        if args.fuzz == 0:
            args.fuzz = 5

    if args.depmap:
        args.probe = True

    if args.registry:
        _run_registry(args)
    elif args.directory:
        _run_files(args)
    else:
        p.print_help()
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        # kernelbox._worker_proto.NoCudaDeviceError, by name so --help need not import torch.
        if type(exc).__name__ != "NoCudaDeviceError":
            raise
        sys.exit(f"kbox batch: {exc}")
