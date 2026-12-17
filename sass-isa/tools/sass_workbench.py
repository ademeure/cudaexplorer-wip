#!/usr/bin/env python3
"""sass_workbench — one-command SASS round-trip for humans and LLMs.

Wraps the spine (cuda-edit dump/apply + the fail-closed schema assembler +
control-word-preserving in-place edit) behind two subcommands with JSON I/O, so
the whole edit loop is a single call instead of six manual steps.

  sass_workbench.py decode <cubin> [--kernel NAME] [--json]
      List every kernel's SASS with byte offset, 128-bit hex, and decoded
      scheduling control word — the map you edit against.

  sass_workbench.py edit <cubin> -o <out.cubin>
      --at OFFSET=SASS [--at OFFSET=SASS ...] [--kernel NAME] [--json] [--dry-run]
      Apply one or more SAME-LENGTH in-place edits (operand/opcode/immediate),
      each preserving its original control word, then re-emit a runnable cubin.
      Fail-closed: any line that will not assemble aborts the whole edit.

cuda-edit binary: $CUDA_EDIT or the sibling cudaparsers/ build (make cuda-edit).
Schema: $NV_SCHEMA or ../schema.json.  (Linux + nvdisasm required for decode.)
"""
from __future__ import annotations
import os, sys, json, re, subprocess, tempfile, shutil

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from rsi_core import ctrl, nvdisasm as nvd  # noqa: E402
import sass_edit as SE  # noqa: E402

CUDA_EDIT = SE.default_cuda_edit(required=False)


def _ce():
    """cuda-edit path; late-raises the actionable $CUDA_EDIT error when missing."""
    return CUDA_EDIT or SE.default_cuda_edit()
SCHEMA = (os.environ.get("SASS_ISA_SCHEMA")  # Canonical wins; NV_SCHEMA is the permanent alias.
          or os.environ.get("NV_SCHEMA")
          or os.path.join(_HERE, os.pardir, "schema.json"))

def decode_ctrl(ic):
    """The control-word fields of ``ic`` (rsi_core.ctrl), with no barrier as None."""
    d = ctrl.unpack(ic)
    for k in ("wbar", "rbar"):
        if d[k] == ctrl.BARRIER_NONE:
            d[k] = None
    return d


def _dump(cubin, into):
    subprocess.run([_ce(), "dump", cubin, into], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    manifest = json.load(open(os.path.join(into, "manifest.json")))
    return manifest


def _kernels(manifest):
    out = []
    for cub in manifest.get("cubins", []):
        d = cub.get("dir", "")
        sm = cub.get("sm")
        sm = f"sm_{sm}" if isinstance(sm, int) else sm
        for k in cub.get("kernels", []):
            out.append({"idx": cub.get("idx"), "dir": d, "sm": sm,
                        "name": k.get("name"),
                        "bin": os.path.join(d, k.get("bin", ""))})
    return out


def _nvdisasm_offsets(cubin):
    """offset(int) -> sass text, from nvdisasm -c."""
    try:
        out = nvd.disasm(cubin, "-c")
    except Exception:
        return {}
    m = {}
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("/*") and "*/" in s[2:]:
            off_s, rest = s[2:].split("*/", 1)
            try:
                off = int(off_s, 16)
            except ValueError:
                continue
            txt = rest.strip().rstrip(";").strip()
            if txt:
                m[off] = txt
    return m


def cmd_decode(cubin, kernel=None, as_json=False):
    work = tempfile.mkdtemp(prefix="swb_")
    try:
        manifest = _dump(cubin, work)
        kerns = _kernels(manifest)
        text_by_off = _nvdisasm_offsets(cubin)
        result = []
        for k in kerns:
            if kernel and k["name"] != kernel:
                continue
            binpath = os.path.join(work, k["bin"])
            data = open(binpath, "rb").read()
            inss = []
            for i in range(len(data) // 16):
                off = i * 16
                ic = int.from_bytes(data[off:off + 16], "little")
                inss.append({"idx": i, "offset": off,
                             "hex": f"{ic:032x}", "sass": text_by_off.get(off, ""),
                             "ctrl": decode_ctrl(ic)})
            result.append({"kernel": k["name"], "sm": k["sm"], "n": len(inss),
                           "instructions": inss})
        if as_json:
            print(json.dumps(result, indent=2)); return 0
        for kr in result:
            print(f"# {kr['kernel']}  ({kr['sm']}, {kr['n']} instr)")
            for ins in kr["instructions"]:
                c = ins["ctrl"]
                bar = ""
                if c["wbar"] is not None: bar += f" wbar={c['wbar']}"
                if c["rbar"] is not None: bar += f" rbar={c['rbar']}"
                if c["wait"]: bar += f" wait=0b{c['wait']:06b}"
                print(f"  /*{ins['offset']:04x}*/ {ins['sass']:<44} "
                      f"[stall={c['stall']} yield={c['yield']}{bar} reuse={c['reuse']}]  {ins['hex']}")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


_REG_RE = re.compile(r"\b(U?R\d+|P\d+)\b")
_ZERO_REGS = {"RZ", "URZ", "PT"}


def _reg_set(sass):
    """Data-carrying registers referenced by a SASS line (zeros/PT excluded)."""
    return frozenset(r for r in _REG_RE.findall(sass or "") if r not in _ZERO_REGS)


def _lint_edit(orig_sass, new_sass):
    """An in-place edit keeps the original control word, sound only if the register read/write set
    is unchanged; flag when it is not (ptxas's scoreboard may no longer protect this row)."""
    if not orig_sass:
        return None
    o, n = _reg_set(orig_sass), _reg_set(new_sass)
    if o != n:
        added = sorted(n - o); removed = sorted(o - n)
        return ("register set changed (" +
                (f"+{','.join(added)} " if added else "") +
                (f"-{','.join(removed)}" if removed else "").strip() +
                ") — preserved control word may no longer be valid; verify the schedule")
    return None


def build_patched(cubin, out, edits, kernel=None, dry_run=False, strict=False):
    """Dump `cubin`, apply same-length in-place `edits` (offset -> sass) and, unless dry_run, write
    a runnable cubin at `out` -> report dict. strict refuses register-set changes. The core of
    `edit` and `tune`."""
    work = tempfile.mkdtemp(prefix="swb_")
    try:
        manifest = _dump(cubin, work)
        kerns = _kernels(manifest)
        target = next((k for k in kerns if kernel is None or k["name"] == kernel), None)
        if target is None:
            raise ValueError(f"kernel {kernel!r} not found (have {[k['name'] for k in kerns]})")
        binpath = os.path.join(work, target["bin"])
        omap = _nvdisasm_offsets(cubin)
        if strict:
            bad = [(off, _lint_edit(omap.get(off), sass)) for off, sass in edits]
            bad = [(off, l) for off, l in bad if l]
            if bad:
                raise ValueError("strict: refusing risky edit(s): " +
                                 "; ".join(f"/*{o:04x}*/ {l}" for o, l in bad))
        applied = []
        for off, sass in edits:
            info = SE.inplace_edit(binpath, off, sass, SCHEMA, dry_run=dry_run)
            lint = _lint_edit(omap.get(off), sass)
            applied.append({"offset": off, "sass": sass, "orig_sass": omap.get(off, ""),
                            "orig_hex": f"{info['orig_ic']:032x}",
                            "new_hex": f"{info['spliced_ic']:032x}",
                            "ctrl_preserved": f"{info['ctrl_kept']:06x}",
                            "operand_bits_changed": info["operand_bits_changed"],
                            "noop": info["noop"], "lint": lint})
        report = {"cubin": cubin, "kernel": target["name"], "sm": target["sm"],
                  "out": out, "dry_run": dry_run, "edits": applied, "wrote": False}
        if not dry_run:
            with open(cubin, "rb") as f:
                original = f.read()         # before cuda-edit may write over it (-o the input)
            subprocess.run([_ce(), "apply", work, out], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            # in place: every .nv.info table of code offsets still holds (rsi_core.nvinfo_tables)
            from rsi_core import nvinfo_tables as _tables
            with open(out, "rb") as g:
                problems = _tables.check_cubin(original, g.read())
            if problems:
                os.unlink(out)
                raise ValueError("nvinfo_tables: the edit would leave the .nv.info tables of code "
                                 "offsets wrong, so nothing was written:\n  " + "\n  ".join(problems[:12]))
            report["wrote"] = True
        return report
    finally:
        shutil.rmtree(work, ignore_errors=True)


def cmd_edit(cubin, out, edits, kernel=None, as_json=False, dry_run=False, strict=False):
    try:
        report = build_patched(cubin, out, edits, kernel, dry_run, strict)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr); return 2
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        for e in report["edits"]:
            flag = " (dry-run)" if dry_run else ""
            tag = "NO-OP" if e["noop"] else ("operands changed" if e["operand_bits_changed"] else "ctrl-only")
            print(f"  /*{e['offset']:04x}*/ -> {e['sass']:<40} [{tag}, ctrl={e['ctrl_preserved']} kept]{flag}")
            if e.get("lint"):
                print(f"      ⚠ lint: {e['lint']}")
        if not dry_run:
            print(f"wrote {out}")
    return 0


def _load_vd():
    import value_divergence
    return value_divergence


def cmd_tune(cubin, edits, runner, dtype="f64", kernel=None, atol=0.0, rtol=0.0,
             html=None, as_json=False):
    """Edit SASS -> runnable cubin -> run baseline and edited through `runner` (`<runner> <cubin>
    <out_buffer>`: fixed inputs, raw output buffer written) -> value divergence. Per-instruction
    localization is the `trace` subcommand.
    """
    import shlex
    vd = _load_vd()
    work = tempfile.mkdtemp(prefix="swbtune_")
    try:
        base_buf = os.path.join(work, "base.bin")
        edit_buf = os.path.join(work, "edit.bin")
        patched = os.path.join(work, "patched.cubin")

        def _run(cu, outp):
            subprocess.run(shlex.split(runner) + [cu, outp], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if not (os.path.exists(outp) and os.path.getsize(outp) > 0):
                raise RuntimeError(f"runner produced no output buffer for {cu}")

        _run(cubin, base_buf)
        report = build_patched(cubin, patched, edits, kernel)
        _run(patched, edit_buf)
        summary = vd.diff(open(base_buf, "rb").read(), open(edit_buf, "rb").read(),
                          dtype, atol, rtol)
        if html:
            vd.to_html(summary, html)

        out = {"kernel": report["kernel"], "sm": report["sm"],
               "edits": [{"offset": e["offset"], "sass": e["sass"]} for e in report["edits"]],
               "divergence": summary, "html": html}
        if as_json:
            print(json.dumps(out, indent=2))
        else:
            v = summary["verdict"]
            tag = {"identical": "✓ IDENTICAL", "within-tol": "~ within-tol", "diverged": "✗ DIVERGED"}[v]
            for e in report["edits"]:
                print(f"  edit /*{e['offset']:04x}*/ -> {e['sass']}")
            print(f"output {tag}  n={summary['n']} exact={summary['exact']} "
                  f"diverged={summary['diverged']} max_ulp={summary['max_ulp']}")
            if html:
                print(f"waveform: {html}")
        return 0 if summary["verdict"] != "diverged" else 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


def cmd_trace(cubin, launch_json, edits, dtype="f64", max_slots=512,
              as_json=False, html=None, window=None, only=None, budget=None):
    """Per-instruction value-trace localization via the injection backend (P6). Baseline `cubin`,
    edited = same-length `--at` edits (none = an identity trace). Both run in one subprocess and
    context; per-warp PC streams are aligned and the first divergence is localized across all
    warps; a clamped trace is inconclusive, never silently partial. `window`, `only` and `budget`
    (P7) shrink the side buffer and are recorded, so the scope is explicit."""
    # Deferred: only `trace` needs these.
    import sass_vtrace as vt, trace_divergence as td, launch_spec as ls
    spec = json.load(open(launch_json))
    kern = spec.get("kernel")  # The launch spec's kernel is authoritative: edit and launch the same one.
    try:
        n_warps = ls.LaunchSpec(spec).n_warps
    except ls.LaunchSpecError as e:
        print(f"trace error: bad launch spec — {e}", file=sys.stderr); return 2
    if budget is not None:  # Fit the ceiling including the guard slot.
        max_slots = max(1, (budget - vt.SLOT_BYTES) // (n_warps * vt.SLOT_BYTES))
    work = tempfile.mkdtemp(prefix="swbtrace_")
    try:
        if edits:
            edit_cubin = os.path.join(work, "edited.cubin")
            try:
                build_patched(cubin, edit_cubin, edits, kern)
            except (ValueError, subprocess.CalledProcessError, FileNotFoundError) as e:
                print(f"trace error: bad edit — {e}", file=sys.stderr); return 2
        else:
            edit_cubin = cubin
        try:
            base, edit = vt.capture_pair(cubin, edit_cubin, launch_json, max_slots=max_slots,
                                         window=window, only=only, workdir=work)
        except vt.VTraceError as e:
            print(f"trace error: {e}", file=sys.stderr); return 2

        g = td.diff_vtrace(base["warps"], edit["warps"], dtype=dtype)
        fd = g["first_divergence"]
        gate = base["gate_ok"] and edit["gate_ok"]
        clamped = base["clamped"] or edit["clamped"]
        # The trace sees only dumped producers, so an edit rewiring what reaches an STG changes the
        # output with no captured value: compare the outputs so IDENTICAL is never reported on a
        # diverged kernel.
        out_div = any(base["output"][k] != edit["output"][k] for k in base["output"])
        if not gate:
            verdict = "gate-failed"
        elif clamped:
            verdict = "inconclusive-clamped"
        elif out_div and g["verdict"] == "identical":
            verdict = "output-diverged-unlocalized"  # Output changed but no dumped value did.
        else:
            verdict = g["verdict"]
        # A windowed or filtered run is valid only within its scope: outside it a divergence is
        # invisible.
        scoped = window is not None or only is not None
        coverage = {"window": [f"0x{window[0]:x}", f"0x{window[1]:x}"] if window else None,
                    "only": sorted(only) if only else None, "max_slots": max_slots,
                    "side_bytes": n_warps * max_slots * vt.SLOT_BYTES + vt.SLOT_BYTES}  # Plus the guard slot.
        out = {"kernel": kern, "n_warps": g["n_warps"],
               "edits": [{"offset": o, "sass": s} for o, s in edits],
               "master_gate_ok": gate, "clamped": clamped, "output_diverged": out_div, "verdict": verdict,
               "coverage": coverage,
               "first_divergence": fd, "warps_diverged": g["warps_diverged"],
               "per_off": {f"0x{o:x}": e for o, e in g["per_off"].items()}}
        if html and g["per_warp"]:
            # A diverged warp that has a per-warp trace (the headline may list one that does not),
            # else any traced warp.
            cand = [w for w in (fd.get("warps") if fd else []) if w in g["per_warp"]]
            w = cand[0] if cand else min(g["per_warp"])
            _load_vd().to_html(td.to_waveform_vtrace(g["per_warp"][w]), html)
            out["html"] = html
        if as_json:
            print(json.dumps(out, indent=2))
        else:
            print(f"trace: kernel {kern}, {g['n_warps']} warps"
                  + (f", {len(edits)} edit(s)" if edits else " (identity)"))
            for o, s in edits:
                print(f"  edit /*{o:04x}*/ -> {s}")
            if scoped:
                parts = ([f"window [0x{window[0]:x},0x{window[1]:x})"] if window else []) + \
                        ([f"only {{{','.join(sorted(only))}}}"] if only else [])
                print(f"⊂ COVERAGE {' + '.join(parts)} — localization valid ONLY in this scope "
                      f"({coverage['side_bytes']} B side buffer)")
            print(f"master gate: {'✓ instrumented == uninstrumented' if gate else '✗ FAILED (instrumentation not transparent — nondeterminism or a bug)'}")
            if clamped:
                print(f"⚠ INCONCLUSIVE: trace CLAMPED (a warp filled max_slots={max_slots}); raise --max-slots")
            elif verdict == "identical":
                print(f"✓ IDENTICAL  no per-instruction divergence, output unchanged ({g['n_warps']} warps)")
            elif verdict == "output-diverged-unlocalized":
                print("✗ OUTPUT DIVERGED, but NOT localized to a captured value — the edit changed data\n"
                      "  flow (e.g. a store's source operand) or a non-dumped producer, so no dumped\n"
                      "  value differs. Inspect the store operands / widen producer coverage.")
            elif fd:
                k = fd["kind"]; wl = fd["warps"]
                where = f"all {g['n_warps']}" if len(wl) == g["n_warps"] else f"{len(wl)}"
                u = f", max_ulp={fd['max_ulp']}" if fd.get("max_ulp") else ""
                loc = (f"/*{fd['off']:04x}*/ {fd.get('sass', '')}" if fd.get("off") is not None
                       else f"warp-presence (warps {wl})")
                print(f"✗ DIVERGED  first divergence at {loc}  ({k}, {where} warps, dyn-step {fd['step']}{u})")
                print(f"  {len(g['per_off'])} instruction(s) diverged across warps"
                      + ("" if out_div else "; final output UNCHANGED (intermediate-only divergence)"))
            if html:
                print(f"waveform: {html}")
        return 2 if (not gate or clamped) else (0 if verdict == "identical" else 1)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _parse_at(s):
    if "=" not in s:
        raise SystemExit(f"--at expects OFFSET=SASS, got {s!r}")
    off_s, sass = s.split("=", 1)
    return int(off_s.strip(), 0), sass.strip()


def _main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__); return 0
    sub, rest = argv[0], argv[1:]
    if sub == "decode":
        cubin = None; kernel = None; aj = False
        i = 0
        while i < len(rest):
            a = rest[i]
            if a == "--kernel": i += 1; kernel = rest[i]
            elif a == "--json": aj = True
            elif not a.startswith("-"): cubin = a
            i += 1
        if not cubin: print("usage: decode <cubin>", file=sys.stderr); return 2
        return cmd_decode(cubin, kernel, aj)
    if sub == "edit":
        cubin = None; out = None; kernel = None; aj = False; dry = False; edits = []; strict = False
        i = 0
        while i < len(rest):
            a = rest[i]
            if a in ("-o", "--out"): i += 1; out = rest[i]
            elif a == "--at": i += 1; edits.append(_parse_at(rest[i]))
            elif a == "--kernel": i += 1; kernel = rest[i]
            elif a == "--json": aj = True
            elif a == "--dry-run": dry = True
            elif a == "--strict": strict = True
            elif not a.startswith("-"): cubin = a
            i += 1
        if not cubin or (not out and not dry):
            print("usage: edit <cubin> -o <out> --at OFFSET=SASS [...] [--strict] [--dry-run]",
                  file=sys.stderr); return 2
        if not edits:
            print("error: no --at edits given", file=sys.stderr); return 2
        return cmd_edit(cubin, out, edits, kernel, aj, dry, strict)
    if sub == "tune":
        cubin = None; kernel = None; aj = False; runner = None; dtype = "f64"
        html = None; atol = 0.0; rtol = 0.0; edits = []
        i = 0
        while i < len(rest):
            a = rest[i]
            if a == "--at": i += 1; edits.append(_parse_at(rest[i]))
            elif a == "--runner": i += 1; runner = rest[i]
            elif a == "--dtype": i += 1; dtype = rest[i]
            elif a == "--kernel": i += 1; kernel = rest[i]
            elif a == "--html": i += 1; html = rest[i]
            elif a == "--atol": i += 1; atol = float(rest[i])
            elif a == "--rtol": i += 1; rtol = float(rest[i])
            elif a in ("--trace", "--trace-html", "--regs"):
                print("error: the cuda-gdb `tune --trace` path was removed. For per-instruction\n"
                      "localization use the SASS-injection tracer:\n"
                      "  sass_workbench trace <cubin> --launch spec.json [--at OFF=SASS ...]",
                      file=sys.stderr)
                return 2
            elif a == "--json": aj = True
            elif not a.startswith("-"): cubin = a
            i += 1
        if not cubin or not runner or not edits:
            print("usage: tune <cubin> --runner '<cmd>' --at OFFSET=SASS [...] "
                  "[--dtype f64] [--html out.html] [--json]\n"
                  "  runner is invoked as: <cmd> <cubin> <out_buffer> (output-buffer divergence).\n"
                  "  For per-instruction localization use the `trace` subcommand.", file=sys.stderr)
            return 2
        return cmd_tune(cubin, edits, runner, dtype, kernel, atol, rtol, html, aj)
    if sub == "trace":
        cubin = None; launch = None; aj = False; edits = []
        dtype = "f64"; max_slots = 512; html = None; window = None; only = None; budget = None
        i = 0
        while i < len(rest):
            a = rest[i]
            if a == "--launch": i += 1; launch = rest[i]
            elif a == "--at": i += 1; edits.append(_parse_at(rest[i]))
            elif a == "--dtype": i += 1; dtype = rest[i]
            elif a == "--max-slots": i += 1; max_slots = int(rest[i])
            elif a == "--window":
                i += 1; lo, hi = rest[i].split(":"); window = (int(lo, 0), int(hi, 0))
            elif a == "--only": i += 1; only = frozenset(rest[i].split(","))
            elif a == "--budget": i += 1; budget = int(rest[i], 0)
            elif a == "--html": i += 1; html = rest[i]
            elif a == "--json": aj = True
            elif not a.startswith("-"): cubin = a
            i += 1
        if not cubin or not launch:
            print("usage: trace <cubin> --launch spec.json [--at OFFSET=SASS ...]\n"
                  "             [--dtype f64] [--max-slots N] [--window LO:HI] [--only DFMA,LDG]\n"
                  "             [--budget BYTES] [--json] [--html w.html]\n"
                  "  Per-instruction value-trace localization (SASS-injection backend).\n"
                  "  baseline = <cubin>; edited = <cubin> + the --at same-length edits (none => identity).\n"
                  "  --at OFFSET=SASS replaces the instruction at byte OFFSET (e.g. --at 0x140='DFMA R4, R2, R4, 6').\n"
                  "  --window/--only/--budget bound the instrumented producers to manage side-buffer volume\n"
                  "  (localization is then valid only within that scope; reported explicitly).\n"
                  "  --launch is a declarative JSON launch spec (kernel/grid/block/inputs/outputs/params);\n"
                  "  its `kernel` field selects which kernel is edited AND launched.\n"
                  "  Localizes the first divergence across ALL warps; fails loud on a clamped trace.",
                  file=sys.stderr)
            return 2
        return cmd_trace(cubin, launch, edits, dtype, max_slots, aj, html, window, only, budget)
    print(f"unknown subcommand {sub!r}", file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
