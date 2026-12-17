"""A captured graph's ops checked on a hosted GPU through the KernelBox MCP: build writes one
run_cubin@1 item per op the CUDA reference registry can provably compute (refusing the rest by
name), submit sends them and prints PASS/FAIL/ERROR per op. A PASS covers this op on these values
on that GPU, nothing more (docs/TORCH_GRAPH_TO_KERNELBOX.md 5)."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import tg_opdump

MANIFEST_FORMAT = "torch_graph/kbox-remote@1"
RESULTS_FORMAT = "torch_graph/kbox-remote-results@1"
#: the worker result protocol this reader judges
RESULT_KIND = "run_cubin_result@1"
#: the inline bytes (inputs + expected) one item may carry
DEFAULT_MAX_INLINE_BYTES = 16 << 20
#: ops that only reinterpret memory (no kernel to check); multi-output views
#: (split, unbind) included
VIEW_OPS = frozenset({
    "t", "view", "_unsafe_view", "reshape", "expand", "expand_as", "permute",
    "transpose", "alias", "detach", "unsqueeze", "squeeze", "slice",
    "select", "split", "split_with_sizes", "unbind", "chunk", "as_strided",
    "view_as", "flatten", "unflatten", "lift_fresh", "lift_fresh_copy",
    "_reshape_alias", "numpy_T",
})
_SECTION_PREFIX = {"forward": "fw", "backward": "bw", "optimizer": "opt"}
#: a Python number in the tensor slot of these ops binds the registry's
#: scalar entry, the number its ``scalar`` param (an explicit, audited table)
SCALAR_TABLE = {("add", "Tensor"): "add_scalar", ("sub", "Tensor"): "sub_scalar",
                ("mul", "Tensor"): "mul_scalar", ("div", "Tensor"): "div_scalar"}
#: ops whose tensor-list argument the registry lowers (cat of 2 or 3)
LIST_OPS = frozenset({"cat"})
#: kbox-submit's total wait for a GPU app that is still importing
GPU_APP_RETRY_S = 300.0
#: one run_cubin_batch request's encoded size (the router caps 128 MB)
MAX_REQUEST_BYTES = 96 << 20
_TAIL_NOTE = ("the registry buffer is larger than the result: compared whole, "
              "the extra elements against a NaN sentinel; a kernel that writes "
              "a NaN into the tail matches the sentinel, so it is not a pass "
              "signal for those elements")
INSTALL_HINT = ("torch_graph kbox --remote and kbox-submit need kernelbox: from "
                "the repo root, uv pip install -e 'torchgraph[remote]' && uv pip "
                "install --no-deps -e studio/kernelbox/python -e studio/kerneltools/python "
                "(TORCH_GRAPH_TO_KERNELBOX.md §5.1)")


def require_kernelbox():
    """kernelbox's remote_item, or SystemExit with one line naming the install (a missing kernelbox
    once gave a raw traceback)."""
    try:
        from kernelbox.ref_kernels import remote_item
    except ImportError as e:
        raise SystemExit(f"{INSTALL_HINT} [{e}]") from None
    return remote_item


def _is_getitem(call: str) -> bool:
    return call.endswith("getitem")


def _aten(call: str):
    parts = call.split(".")
    if len(parts) >= 4 and parts[:3] == ["torch", "ops", "aten"]:
        return parts[3], (parts[4] if len(parts) > 4 else None)
    return None


def _ref_in_list(v) -> bool:
    if isinstance(v, dict):
        if "tuple" in v:
            return any(isinstance(x, dict) and "ref" in x for x in v["tuple"]) \
                or any(_ref_in_list(x) for x in v["tuple"])
        return False
    if isinstance(v, (list, tuple)):
        return any((isinstance(x, dict) and "ref" in x) or _ref_in_list(x)
                   for x in v)
    return False


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _source(op) -> str:
    where = f"{os.path.basename(op.source_file)}:{op.source_line}" \
        if op.source_file else ""
    mod = op.module_path or ""
    return " ".join(x for x in (mod, f"({where})" if where else "") if x) \
        or "(no source)"


def _bool_literals(name, overload, op) -> dict:
    """The call's bool arguments by schema name, defaults included: the binder prefers a tied
    variant that agrees with them."""
    try:
        import torch
        sch = getattr(getattr(torch.ops.aten, name),
                      overload or "default")._schema
    except Exception:
        return {}
    bools = {a.name for a in sch.arguments if str(a.type) == "bool"}
    out = {a.name: a.default_value for a in sch.arguments
           if a.name in bools and isinstance(a.default_value, bool)}
    pos = [a for a in sch.arguments if not a.kwarg_only]
    given = [(a.name, v) for a, v in zip(pos, op.args)]
    given += list(op.kwargs.items())
    out.update({k: v for k, v in given if k in bools and isinstance(v, bool)})
    return out


def _scalar_lowering(name, overload, op):
    entry = SCALAR_TABLE.get((name, overload))
    if entry is None or len(op.args) != 2:
        return None
    a, b = op.args
    if not (isinstance(a, dict) and "ref" in a) or not _number(b):
        return None
    params = {"scalar": float(b)}
    for k, v in op.kwargs.items():
        if k == "alpha" and _number(v) and name in ("add", "sub"):
            params["alpha"] = float(v)
        else:
            return None
    return entry, params


def build(h5, out_dir, *, sections=("forward",), strategy: str = "line",
          atol: float | None = None, rtol: float | None = None,
          max_inline_bytes: int = DEFAULT_MAX_INLINE_BYTES) -> dict:
    """Write ``request.json``, ``manifest.json`` and ``refused.txt`` for the ops of ``sections`` in
    op dump ``h5`` under ``out_dir``."""
    ri = require_kernelbox()
    from torch_graph.kbox_render import _Source, list_groups

    h5 = os.path.abspath(str(h5))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # a build that stops half way must not leave an older build's files to
    # be submitted as this one's
    for name in ("request.json", "manifest.json", "refused.txt",
                 "results.json"):
        (out / name).unlink(missing_ok=True)
    items, rows, refused, views = [], [], [], []
    with tg_opdump.open(h5) as d:
        src = _Source(d)
        for sec in sections:
            ops, seen = [], set()
            for g in list_groups(d, sec, strategy):
                for op in g.ops:
                    key = op.outputs[0] if op.outputs else op.name
                    if key not in seen:
                        seen.add(key)
                        ops.append(op)
            # a tuple op's outputs: its getitems, by index
            parts: dict = {}
            for op in ops:
                if _is_getitem(op.call) and op.refs() and len(op.args) >= 2 \
                        and isinstance(op.args[1], int) and op.outputs:
                    parts.setdefault(op.refs()[0], {})[op.args[1]] = op.outputs[0]
            prefix = _SECTION_PREFIX.get(sec, sec[:3])
            for op in ops:
                fx = op.outputs[0] if op.outputs else op.name

                def refuse(code, detail, name=None):
                    refused.append({"section": sec, "fx_name": fx,
                                    "op": name or op.call, "code": code,
                                    "detail": detail,
                                    "next": ri.NEXT_STEP.get(code, ""),
                                    "source": _source(op)})

                if _is_getitem(op.call):
                    views.append(fx)
                    continue
                at = _aten(op.call)
                if at is None:
                    refuse("no_registry_kernel", f"not an ATen op ({op.call})")
                    continue
                name, overload = at
                if name in VIEW_OPS:
                    views.append(fx)
                    continue
                args = list(op.args) + list(op.kwargs.values())
                if any(_ref_in_list(a) for a in args):
                    want_n = ri.registry_tensor_count(name)
                    if name not in LIST_OPS:
                        refuse("list_arg", "a list of tensors", name)
                        continue
                    if len(op.refs()) != want_n:
                        refuse("list_arg", f"{name} of {len(op.refs())} tensors; "
                               f"the registry entry is lowered for {want_n}",
                               name)
                        continue
                if len(op.outputs) > 1:
                    refuse("multi_output", "the op returns several named outputs",
                           name)
                    continue
                reg, params, reg_overload = name, None, overload
                low = _scalar_lowering(name, overload, op)
                if low:      # the scalar entry's own overload is aten's .Scalar
                    reg, params = low
                    reg_overload = None
                # the outputs to check: the op's own tensor, or its getitems
                if fx in parts:
                    idx = parts[fx]
                    known = len(ri.OUTPUT_NAMES.get(reg, ())) or (max(idx) + 1)
                    if sorted(idx) != list(range(known)):
                        names = ri.OUTPUT_NAMES.get(reg) or tuple(
                            f"output {i}" for i in range(known))
                        held = [names[i] for i in sorted(idx) if i < len(names)]
                        lack = [n for i, n in enumerate(names) if i not in idx]
                        n_entry = ri.registry_output_count(reg) or 1
                        why = (f"; the registry entry writes {', '.join(names[:n_entry])} "
                               f"only: it must write {' and '.join(names[n_entry:])} too"
                               if n_entry < known else "")
                        refuse("multi_output", f"the op returns {', '.join(names)}; "
                               f"the dump holds {', '.join(held)} only "
                               f"({', '.join(lack)} not in it){why}", reg)
                        continue
                    out_names = [idx[i] for i in range(known)]
                else:
                    out_names = [fx]
                keys = [src.resolve(r, sec) for r in op.refs()]
                okeys = [src.resolve(o, sec) for o in out_names]
                missing = [r for r, k in zip(op.refs(), keys) if k is None]
                missing += [o for o, k in zip(out_names, okeys) if k is None]
                if missing:
                    refuse("not_in_h5", f"missing {missing}", reg)
                    continue
                ins = [d.tensor(k) for k in keys]
                wants = [d.tensor(k) for k in okeys]
                if any(t.numel() == 0 for t in ins + wants):
                    refuse("empty", "a zero-element tensor", reg)
                    continue
                b = ri.bind(reg, ins, wants if len(wants) > 1 else wants[0],
                            overload=reg_overload,
                            scalar_literal=any(_number(a) for a in op.args),
                            param_values=params,
                            int_literals=[a for a in op.args if _number(a)
                                          and isinstance(a, int)],
                            bool_literals=_bool_literals(name, overload, op))
                if isinstance(b, ri.Refusal):
                    refuse(b.code, b.detail, reg)
                    continue
                nbytes = ri.item_inline_bytes(b, wants)
                if nbytes > max_inline_bytes:
                    refuse("too_large", f"{nbytes} inline bytes > cap "
                           f"{max_inline_bytes}", reg)
                    continue
                try:
                    item = ri.run_item(b, wants, atol=atol, rtol=rtol)
                except ValueError as e:     # no step launches at these dims
                    refuse("no_launch_plan", str(e), reg)
                    continue
                ri.validate_item(item)      # an item the MCP refuses is a bug
                exp = item["outputs"][0]["expected"]
                override = atol is not None or rtol is not None
                row = {
                    "id": f"{prefix}_{fx}", "section": sec, "fx_name": fx,
                    "op": reg, "call": op.call, "variant": b.variant,
                    "dims": b.dims, "source": _source(op),
                    "precision": b.precision,
                    "min_sm": b.min_sm,
                    "out_shape": [int(x) for x in wants[0].shape],
                    "outputs": [{"fx_name": o, "shape": [int(x) for x in t.shape],
                                 "numel": int(t.numel())}
                                for o, t in zip(out_names, wants)],
                    "atol": exp["atol"], "rtol": exp["rtol"],
                    "tolerance_from": "override" if override else "registry",
                    "tolerance_rule": (f"override: atol {exp['atol']:g}, rtol "
                                       f"{exp['rtol']:g}") if override
                                      else b.tolerance_rule,
                    "cpu_residual": b.cpu_residual,
                    "inline_bytes": nbytes}
                if getattr(b, "literal_note", ""):
                    row["variant_note"] = b.literal_note
                if b.tail:
                    row["tail"] = {"result": int(wants[0].numel()),
                                   "buffer": int(b.out_numels[0]),
                                   "elements": int(b.tail), "note": _TAIL_NOTE}
                items.append(item)
                rows.append(row)
    (out / "request.json").write_text(json.dumps({"items": items}))
    manifest = {"format": MANIFEST_FORMAT, "h5": h5,
                "sections": list(sections), "strategy": strategy,
                "items": rows, "refused": refused, "views": views}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    lines = [f"{r['section']} {r['fx_name']} {r['op']} {r['code']}: "
             f"{r['detail']} -> next: {r['next']}" for r in refused]
    (out / "refused.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return {"items": rows, "refused": refused, "views": len(views),
            "out_dir": str(out)}


def print_build(summary: dict, file=None) -> None:
    file = file or sys.stdout
    from collections import Counter
    codes = Counter(r["code"] for r in summary["refused"])
    print(f"{len(summary['items'])} op(s) bound, {summary['views']} view(s) "
          f"skipped, {len(summary['refused'])} refused"
          + (" (" + ", ".join(f"{c} {n}" for c, n in sorted(codes.items()))
             + "; see refused.txt)" if codes else ""), file=file)
    print(f"  wrote {summary['out_dir']}/request.json, manifest.json, "
          "refused.txt", file=file)
    print(f"  next: python -m torch_graph kbox-submit {summary['out_dir']} "
          "[--gpu-type T]   (needs KBOX_MCP_URL and its token, e.g. "
          "KBOX_MCP_TOKEN_FILE, or KBOX_MCP_BOUNDARY)",
          file=file)




def _unravel(index: int, shape) -> list:
    out = []
    for dim in reversed(list(shape) or [1]):
        out.append(index % dim if dim else 0)
        index //= dim if dim else 1
    return list(reversed(out))


def _fmt(v) -> str:
    return f"{v:.2e}" if isinstance(v, (int, float)) and not isinstance(v, bool) \
        else str(v)


def _g(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) \
        else str(v)


def _n_expected(item: dict) -> int:
    return sum(1 for o in (item.get("outputs") or [])
               if isinstance(o, dict) and "expected" in o)


def _verdict(res: dict, expects: int = 1) -> tuple[str, list]:
    """(PASS|FAIL|ERROR|RAN, compare rows), fail closed: ok false with outputs and a compare is
    FAIL; an item that did not run, another protocol or an unjudgeable compare is ERROR; RAN
    only when no expected was sent."""
    if not isinstance(res, dict) or res.get("error") \
            or res.get("mode") != "gpu_run_cubin" \
            or res.get("kind") != RESULT_KIND \
            or not res.get("outputs"):
        return "ERROR", []
    cmp_ = res.get("compare")
    if not isinstance(cmp_, dict):
        return ("RAN" if not expects and res.get("ok") is not False
                else "ERROR"), []
    # positions matter: the worker's rows line up with the item's outputs
    # (a null row is an output without `expected`); every output of ours
    # carries one, so exactly that many judged rows, none null
    raw = cmp_.get("outputs")
    rows = [r for r in (raw or []) if isinstance(r, dict)]
    if not isinstance(raw, list) or len(raw) != max(expects, 1) \
            or len(rows) != len(raw) or not isinstance(cmp_.get("pass"), bool) \
            or not all(isinstance(r.get("ok"), bool) for r in rows):
        return "ERROR", rows
    good = cmp_["pass"] and all(r["ok"] for r in rows) and res.get("ok") is True
    return ("PASS" if good else "FAIL"), rows


def _again(d, mid) -> str:
    return f"      re-run alone: python -m torch_graph kbox-submit {d} --only {mid}"


def _report(m: dict, verdict: str, rows, res, d) -> list[str]:
    dims = ",".join(f"{k}={v}" for k, v in (m.get("dims") or {}).items())
    head = f"{verdict:5s} {m['id']:22s} {m.get('op', '?')}[{dims}]  {m.get('source', '')}"
    if verdict == "PASS":
        r0 = rows[0] if rows else {}
        worst = max((r.get("max_abs") or 0.0 for r in rows), default=0.0)
        line = head + f"  max_abs {_fmt(worst)}"
        if m.get("precision") == "bf16":
            return [line + f" ({m.get('tolerance_rule')})"]
        n = len(rows)
        return [line + f" (atol {m.get('atol', r0.get('atol')):g})"
                + (f" [{n} outputs]" if n > 1 else "")]
    if verdict == "ERROR":
        err = str((res or {}).get("error") or
                  ("a compare this reader cannot judge" if rows
                   or isinstance((res or {}).get("compare"), dict)
                   else "no usable result for this item"))
        return [head, f"      error: {err}", _again(d, m["id"])]
    if verdict == "RAN":
        return [head + "  (ran; no expected value)"]
    outs = m.get("outputs") or [{"shape": m.get("out_shape") or []}]
    out = [head]
    for k, row in enumerate(rows):
        if row.get("ok") is True:
            continue
        shape = outs[k]["shape"] if k < len(outs) else []
        tag = f"output {k}: " if len(rows) > 1 else ""
        out.append(f"      {tag}max_abs {_fmt(row.get('max_abs'))} (atol "
                   f"{row.get('atol', m.get('atol'))}, rtol "
                   f"{row.get('rtol', m.get('rtol'))})  max_rel "
                   f"{_fmt(row.get('max_rel'))}  failed "
                   f"{row.get('failed_elements')}/{row.get('numel')}  "
                   f"nan/inf mismatch {row.get('nonfinite_mismatch', 0)}")
        tail = m.get("tail") if k == 0 else None
        for w in (row.get("worst") or [])[:3]:
            if not (isinstance(w, dict) and isinstance(w.get("index"), int)):
                continue
            i = w["index"]
            where = (f"tail element {i} (the kernel wrote past the result)"
                     if tail and i >= tail["result"] else
                     str(_unravel(i, shape)))
            out.append(f"      worst {where} got {_g(w.get('got'))} want "
                       f"{_g(w.get('want'))} (|diff| {_g(w.get('abs_diff'))})")
    if m.get("tail"):
        out.append("      sentinel tail: a result element left as the NaN "
                   "sentinel reads as a skipped element")
    cr = m.get("cpu_residual")
    if cr is not None:
        out.append(f"      cpu replay of the registry reference vs the capture: "
                   f"{_fmt(cr)} (inside tolerance): the GPU kernel, not the "
                   "binding, differs")
    out.append(_again(d, m["id"]))
    return out


def _chunks(items: list, *, max_items: int, max_bytes: int = MAX_REQUEST_BYTES):
    """items cut into calls of at most max_items under max_bytes encoded (one oversized item goes
    alone)."""
    out, cur, size = [], [], 0
    for it in items:
        n = len(json.dumps(it))
        if cur and (len(cur) >= max_items or size + n > max_bytes):
            out.append(cur)
            cur, size = [], 0
        cur.append(it)
        size += n
    if cur:
        out.append(cur)
    return out


_IMPORTING = re.compile(r"GPU image (?:is )?still importing", re.I)
_RETRY_IN = re.compile(r"Retry in (\d+) s")


def _call(remote, chunk, *, sleep, file, budget_s, clock=None):
    """One run_batch call; a refusal while the GPU app still imports (81-123 s after a deploy) is
    retried within budget_s, anything else raises."""
    clock = clock or time.monotonic
    t0 = clock()
    waited = 0.0          # the sleeps alone: a stand-in clock may not move
    while True:
        try:
            return remote.run_batch(chunk)
        except Exception as e:
            text = str(e)
            if not _IMPORTING.search(text):
                raise
            m = _RETRY_IN.search(text)
            wait = float(m.group(1)) if m else 30.0
            spent = max(clock() - t0, waited)
            wait = max(5.0, min(wait, budget_s - spent))
            if spent + wait > budget_s:
                raise
            print(f"torch_graph kbox-submit: the GPU app is still importing; "
                  f"retrying in {wait:.0f} s", file=file, flush=True)
            sleep(wait)
            waited += wait


def _sm_of(gpu_type):
    if not gpu_type:
        return None
    try:
        from kerneltools.gpu_catalog import gpu_type_to_sm_arch
        m = re.match(r"sm_(\d+)", gpu_type_to_sm_arch(gpu_type))
        return int(m.group(1)) if m else None
    except Exception:
        return None


def submit(remote_dir, *, remote=None, gpu_type: str | None = None,
           boundary: str | None = None, bench: bool = False,
           only=None, extra=None, file=None, sleep=None, clock=None) -> int:
    """Send remote_dir's items through the KernelBox MCP, print verdicts and write results.json. A
    failed chunk stops the run (later items ERROR). Exit 0 all passed, 1 a mismatch, 2 an item
    failed or did not run."""
    file = file or sys.stdout
    sleep = sleep or time.sleep
    d = Path(remote_dir)
    (d / "results.json").unlink(missing_ok=True)

    def refused(msg):
        print(f"refused: {msg}", file=file)
        (d / "results.json").write_text(json.dumps(
            {"format": RESULTS_FORMAT, "status": "refused", "error": msg,
             "items": []}, indent=1))
        return 2
    try:
        manifest = json.loads((d / "manifest.json").read_text())
        items = json.loads((d / "request.json").read_text())["items"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return refused(f"cannot read {d}/manifest.json or request.json ({e})")
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT:
        return refused(f"{d}/manifest.json is not {MANIFEST_FORMAT}")
    rows = manifest.get("items")
    if not isinstance(rows, list) or len(rows) != len(items):
        return refused("request.json and manifest.json disagree")
    pairs = list(zip(rows, items))
    if only:
        want = set(only)
        unknown = want - {m["id"] for m, _ in pairs}
        if unknown:
            return refused(f"no item {sorted(unknown)}")
        pairs = [(m, it) for m, it in pairs if m["id"] in want]
    for xid, xit in extra or ():
        pairs.append(({"id": xid, "op": "probe", "dims": {}, "source": "",
                       "out_shape": []}, xit))
    if not pairs:
        return refused("nothing to submit (every op was refused; see refused.txt)")
    if gpu_type is None and remote is not None:
        gpu_type = getattr(remote, "gpu_type", None)   # an injected Remote's
    sm = _sm_of(gpu_type)
    held = {}           # pair index -> why it is not sent
    for i, (m, _) in enumerate(pairs):
        need = m.get("min_sm")
        if need and sm is not None and sm < need:
            held[i] = (f"not run: this item's kernel needs sm_{need} or newer "
                       f"and --gpu-type {gpu_type} is sm_{sm} (the bf16 tier "
                       "uses sm_90 PTX); use an H100 or newer")
    send, sent_idx = [], []
    for i, (_, it) in enumerate(pairs):
        if i in held:
            continue
        it = dict(it)
        if bench:
            it["benchmark"] = {"benchtime": 0.1}
        send.append(it)
        sent_idx.append(i)
    own = remote is None and bool(send)
    results: list = []
    failure = None
    try:
        if own:
            from kernelbox.remote_run import Remote
            remote = Remote(boundary, gpu_type=gpu_type, priority="background",
                            prog="torch_graph kbox-submit", whole_step=False)
        cap = remote.max_items() if send and hasattr(remote, "max_items") else 64
        chunks = _chunks(send, max_items=cap) if send else []
        for k, chunk in enumerate(chunks):
            try:
                env = _call(remote, chunk, sleep=sleep, file=file,
                            budget_s=GPU_APP_RETRY_S, clock=clock)
                got = env.get("results") if isinstance(env, dict) else None
                if not isinstance(got, list) or len(got) != len(chunk):
                    raise RuntimeError(f"{len(got or [])} result(s) for "
                                       f"{len(chunk)} item(s)")
                results.extend(got)
            except Exception as e:  # RemoteRunError and transport failures
                failure = f"{type(e).__name__}: {e}"
                results.extend({"error": f"not run (chunk {k + 1} failed: "
                                         f"{failure})"} for _ in chunk)
                for later in chunks[k + 1:]:
                    results.extend({"error": "not run (an earlier chunk "
                                             "failed)"} for _ in later)
                break
    except Exception as e:          # preflight, the item cap
        failure = f"{type(e).__name__}: {e}"
    finally:
        if own and remote is not None:
            remote.close()
    full = [{"error": held.get(i, "no result for this item")}
            for i in range(len(pairs))]
    for i, r in zip(sent_idx, results):
        full[i] = r
    results = full
    if failure is not None and not any(
            isinstance(r, dict) and r.get("outputs") for r in results):
        print(f"ERROR: {failure}", file=file)
        print(f"  nothing ran; re-run: python -m torch_graph kbox-submit {d}",
              file=file)
        (d / "results.json").write_text(json.dumps(
            {"format": RESULTS_FORMAT, "status": "failed", "error": failure,
             "items": [{"id": m["id"], "verdict": "ERROR",
                        "error": held[idx] if idx in held else f"not run ({failure})"}
                       for idx, (m, _) in enumerate(pairs)]},
            indent=1))
        return 2
    gpu = next((r.get("gpu") for r in results
                if isinstance(r, dict) and isinstance(r.get("gpu"), dict)), {})
    print(f"torch_graph kbox-submit: {len(send)} item(s) sent"
          + (f", {len(held)} held back" if held else "") + " on "
          f"{getattr(remote, 'name', None) or '?'} · "
          f"{gpu.get('device_name', '?')} ({gpu.get('sm_arch', '?')})",
          file=file)
    out_rows, counts = [], {"PASS": 0, "FAIL": 0, "ERROR": 0, "RAN": 0}
    for (m, it), res in zip(pairs, results):
        verdict, cmp_rows = _verdict(res, expects=_n_expected(it))
        counts[verdict] += 1
        for line in _report(m, verdict, cmp_rows, res, d):
            print(line, file=file)
        res = res if isinstance(res, dict) else {}
        out_rows.append({"id": m["id"], "verdict": verdict,
                         "compare": cmp_rows[0] if cmp_rows else None,
                         "compares": cmp_rows,
                         "tolerance_rule": m.get("tolerance_rule"),
                         "ran": bool(res.get("outputs")),
                         "error": res.get("error") if verdict == "ERROR" else None,
                         "outputs": res.get("outputs"),
                         "benchmark": res.get("benchmark"), "gpu": res.get("gpu"),
                         "result": res})
    n_ref = len(manifest.get("refused") or [])
    print(f"summary: {counts['PASS']} PASS, {counts['FAIL']} FAIL, "
          f"{counts['ERROR']} ERROR"
          + (f", {counts['RAN']} probe(s) ran" if counts["RAN"] else "")
          + f"; {n_ref} op(s) refused at build (refused.txt)", file=file)
    if failure is not None:
        print(f"  a chunk failed ({failure}); the finished chunks' verdicts are "
              f"kept. Re-run the rest: python -m torch_graph kbox-submit {d} "
              "--only <ids>", file=file)
    (d / "results.json").write_text(json.dumps(
        {"format": RESULTS_FORMAT,
         "status": "partial" if failure is not None else "done",
         "error": failure, "gpu": gpu, "items": out_rows}, indent=1))
    if counts["ERROR"]:
        return 2
    return 1 if counts["FAIL"] else 0


def submit_cli(argv=None) -> None:
    """``python -m torch_graph kbox-submit <remote_dir>``."""
    import argparse
    p = argparse.ArgumentParser(
        prog="torch_graph kbox-submit",
        description="Run the items `torch_graph kbox <h5> --remote` wrote on "
                    "a hosted GPU through the KernelBox MCP (KBOX_MCP_URL or "
                    "KBOX_MCP_BOUNDARY selects it), and print a verdict per op.")
    p.add_argument("remote_dir", help="the remote/ directory --remote wrote")
    p.add_argument("--gpu-type", default=None,
                   help="a GPU label from the server's gpu_catalog (default: "
                        "the server's)")
    p.add_argument("--boundary", default=None,
                   help="a boundaries.json name (default: KBOX_MCP_BOUNDARY, "
                        "then KBOX_MCP_URL)")
    p.add_argument("--only", default=None,
                   help="comma-separated item ids (manifest.json) to send")
    p.add_argument("--bench", action="store_true",
                   help="also time each op (0.1 s per item)")
    a = p.parse_args(argv)
    require_kernelbox()
    sys.exit(submit(a.remote_dir, gpu_type=a.gpu_type, boundary=a.boundary,
                    bench=a.bench,
                    only=[x for x in (a.only or "").split(",") if x] or None))
