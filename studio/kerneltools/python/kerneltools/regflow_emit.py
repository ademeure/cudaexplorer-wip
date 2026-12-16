"""regflow's editor-driving half: everything that turns a regflow answer into cubin bytes by running
the SASS workflow (``dump``, edit the rows, ``apply-project``). regflow itself lives in sass-isa, below
the editor, so it plans and checks and this module drives: ``regflow.dualpath`` plans a dual-path load
and builds its rows, ``regflow.emit_checks`` holds the checks on what comes back. The GPU parity gate
over those bytes is measured/tools/regflow_parity.py.

  python -m kerneltools.regflow_emit dual-path --cubin K.cubin --insts 7,8,9,10 --out DIR

``dual-path`` takes every argument of regflow's own ``cli.py dual-path`` and prints the same JSON, with
the emitted cubin and its gates added.

regflow is imported when first needed, because this library also runs where sass-isa is absent
(tests/test_headless.py)."""
import argparse
import json
import os
import shutil
import subprocess
import sys

from rsi_core import paths

WORKFLOW_CMD = [sys.executable, "-m", "kerneltools.sass_workflow"]


def _regflow():
    """Return ``(regflow, regflow)`` from the sass-isa this process resolves."""
    from kerneltools.sassedit import sched
    sched.tools_on_path()
    sched.stall_on_path()
    import regflow
    return regflow, regflow


def _run_workflow(args):
    """One verb of the SASS workflow, as a child that imports this kerneltools, not another
    checkout's. A child because the verbs load their own scheduler tables and R/W tiers, and those
    are process-wide state that regflow's analysis also sets."""
    env = dict(os.environ, PYTHONPATH=paths.child_pythonpath(("kerneltools", "rsi_core"),
                                                             os.environ.get("PYTHONPATH", "")))
    # the interpreter as this process names it now, not as it did when this module loaded: a person's
    # serve starts its programs from a copy of its own once it is inside its view (person_view.py)
    r = subprocess.run([sys.executable, *WORKFLOW_CMD[1:], *args], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError("python %s %s failed:\n%s\n%s"
                           % (" ".join(WORKFLOW_CMD[1:]), args[0],
                              r.stdout[-800:], r.stderr[-800:]))


def _dump(cubin, proj):
    _run_workflow(["dump", cubin, proj, "--overwrite"])


def _apply(proj, out_cubin, redump):
    # an instrumenter's build runs today's record, not a person's kept-words record
    _run_workflow(["apply-project", proj, out_cubin, redump, "--no-sched-kept-words"])
    if not os.path.exists(out_cubin):
        raise RuntimeError("apply-project produced no cubin")


def _find_jsonl(proj):
    out = []
    for root, _dirs, files in os.walk(proj):
        out += [os.path.join(root, f) for f in files
                if f.endswith(".sass.jsonl")]
    if len(out) != 1:
        raise RuntimeError("expected exactly one kernel jsonl, got %d"
                           % len(out))
    return out[0]


def _read_jsonl(path):
    with open(path) as f:
        lines = f.read().splitlines()
    return lines[0], [json.loads(ln) for ln in lines[1:]]


def _write_jsonl(path, header, rows):
    with open(path, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(json.dumps(r, separators=(", ", ": ")) + "\n")


def _discard(path):
    """Remove a cubin that failed a post-emission gate."""
    try:
        os.remove(path)
    except OSError:
        pass


def _project_plan(rows, plan):
    """Install a scheduler plan's control words in dump rows, position by position."""
    if len(rows) != len(plan["stalls"]):
        raise RuntimeError("row/plan count mismatch: %d vs %d"
                           % (len(rows), len(plan["stalls"])))
    for i, row in enumerate(rows):
        row["c"] = [plan["stalls"][i], plan["yields"][i],
                    plan["wrtdb"][i], plan["readb"][i], plan["watdb"][i]]


def _reschedule_deletions(interim, workdir, original, rows):
    """A deletion invalidates the control words (its stall cycles vanish from every chain across
    it), so the shortened kernel is replanned with a full conservative want_barriers schedule, read
    against the ``original`` cubin's program (``rows``: the dump rows ``interim`` was assembled from,
    whose old_pc names each one's original row), projected into a pristine re-dump, re-applied and
    gated by `verify_barriers --cfg`. Any failure raises."""
    rdual, checks = _regflow()
    _path, kernels, err = rdual.parse_cubin(interim)
    if err or len(kernels) != 1:
        raise RuntimeError("deletion reschedule: parse_cubin(interim): %s"
                           % (err or "expected 1 kernel, got %d"
                              % len(kernels)))
    kern = kernels[0]
    _path, kernels0, err = rdual.parse_cubin(original)
    if err or len(kernels0) != 1:
        raise RuntimeError("deletion reschedule: parse_cubin(original): %s"
                           % (err or "expected 1 kernel, got %d"
                              % len(kernels0)))
    # checked_plan = schedule_plan + the encoding-legality audit
    plan, why = rdual.checked_plan(kern.get("arch"), kern,
                                    "deletion_reschedule",
                                    ptxas=rdual.ptxas_program(kernels0[0], kern, rows))
    if plan is None:
        raise RuntimeError("deletion reschedule refused (scheduler gate): "
                           "%s" % (why,))
    proj2 = os.path.join(workdir, "proj_del")
    _dump(interim, proj2)
    path2 = _find_jsonl(proj2)
    header2, rows2 = _read_jsonl(path2)
    _project_plan(rows2, plan)
    _write_jsonl(path2, header2, rows2)
    final = os.path.join(workdir, "mod_scheduled.cubin")
    _apply(proj2, final, os.path.join(workdir, "redump_del"))
    try:
        # the ELF's control fields must equal the plan, then the barrier gate;
        # a failed gate discards the bytes
        checks.verify_encoded_ctrl(final, checks.plan_packed_his(plan),
                                   context="deletion_reschedule")
        blocking, note = rdual.verify_barriers_gate(final)
        if blocking is None:
            raise RuntimeError("deletion reschedule: verify_barriers "
                               "gate failed: %s" % (note,))
        if blocking != 0:
            raise RuntimeError("deletion reschedule: verify_barriers "
                               "reports %d blocking on the final bytes: "
                               "%s" % (blocking, note))
    except Exception:
        _discard(final)
        raise
    return final


def apply_rewrites(cubin, rewrites, workdir):
    """Rewrite instruction texts and rebuild a runnable cubin through dump -> jsonl edit ->
    apply-project, refusing any old-text mismatch. Deletions are rescheduled
    (`_reschedule_deletions`), never shipped with old words; lane-model-gated roots refuse. Returns
    the modified cubin path."""
    _rdual, checks = _regflow()
    checks.validate_rewrites(rewrites)
    proj = os.path.join(workdir, "proj")
    _dump(cubin, proj)
    path = _find_jsonl(proj)
    header, rows = _read_jsonl(path)
    if any(n is None for _i, _o, n in rewrites):
        # deletions shift every subsequent row's byte offset
        checks.refuse_indirect_rows(rows, "apply_rewrites deletion")
    deleted = set()
    for idx, old, new in rewrites:
        if not 0 <= idx < len(rows):
            raise RuntimeError("rewrite index %d out of range" % idx)
        row = rows[idx]
        if checks.norm(row["s"]) != checks.norm(old):
            raise RuntimeError(
                "rewrite %d old-text mismatch: jsonl=%r expected=%r"
                % (idx, row["s"], old))
        if new is None:
            # a merge deletion: the survivors' control words are stale, so the
            # full reschedule below runs
            deleted.add(idx)
            continue
        row["s"] = new.strip().rstrip(";") + ";"
    # a label on a deleted row has no sound relocation (dualpath.build_rows)
    bad_lbl = sorted(i for i in deleted if rows[i].get("labels"))
    if bad_lbl:
        raise RuntimeError(
            "apply_rewrites: deleted row(s) %s carry label definitions "
            "— no sound relocation exists, refusing" % bad_lbl)
    # strip the operand-reuse latch on every rebuild (DEPBAR exempt): a
    # deletion changes the successor of the row before it
    for row in rows:
        checks.strip_reuse_row(row)
    if not deleted:
        # a text rewrite ships the original words under new texts, and stall-0
        # legality depends on the root: untouched rows are attested input,
        # rewritten ones never are
        rewritten = {i for i, _o, n in rewrites if n is not None}
        # norm strips the trailing ';': lroot("NOP;") is not "NOP"
        checks.assert_ctrl_legal(
            [checks.norm(r["s"]) for r in rows],
            [r["c"][0] for r in rows],
            [r["c"][1] for r in rows],
            "apply_rewrites",
            addrs=[int(r["old_pc"], 16) if r.get("old_pc") else None
                   for r in rows],
            trusted=[i not in rewritten for i in range(len(rows))])
    kept = [r for i, r in enumerate(rows) if i not in deleted]
    _write_jsonl(path, header, kept)
    out_cubin = os.path.join(workdir, "mod.cubin")
    _apply(proj, out_cubin, os.path.join(workdir, "redump"))
    if deleted:
        return _reschedule_deletions(out_cubin, workdir, cubin, kept)
    return out_cubin


def apply_move(cubin, moved_texts, packed_his, workdir, new_order=None):
    """Reorder a kernel per a `move --emit` answer and install the scheduler's control words. With
    ``new_order`` rows apply positionally (the scheduler's contract, and needed when the jsonl render
    differs from nvdisasm's); without, by normalized text, first unused wins. Reuse is stripped from
    every row, `c` fields are replaced from the packed high words, labels are re-pinned and the
    applied cubin must pass `verify_encoded_targets`."""
    _rdual, checks = _regflow()
    if len(packed_his) != len(moved_texts):
        raise RuntimeError("packed_his %d != moved_texts %d — a long "
                           "vector would truncate silently"
                           % (len(packed_his), len(moved_texts)))
    # encoding legality first: packed_his is caller-supplied, and nothing else
    # on this path sees a stall 0 on an ordinary op
    _st, _yl = checks.packed_stalls_yields(packed_his)
    expected_texts = [checks.strip_reuse_text(t) for t in moved_texts]
    checks.assert_ctrl_legal(expected_texts, _st, _yl, "apply_move",
                              addrs=[16 * p for p in range(len(moved_texts))])
    proj = os.path.join(workdir, "proj_mv")
    _dump(cubin, proj)
    path = _find_jsonl(proj)
    header, rows = _read_jsonl(path)
    if len(rows) != len(moved_texts):
        raise RuntimeError("row count %d != moved_texts %d"
                           % (len(rows), len(moved_texts)))
    for row in rows:
        checks.strip_reuse_row(row)
    checks.check_dup_text_signatures(rows)
    if new_order is not None:
        # repin_labels validates ``order`` as a permutation
        order = list(new_order)
    else:
        used = [False] * len(rows)
        order = []
        for t in expected_texts:
            for i, row in enumerate(rows):
                if not used[i] and checks.texts_match(row["s"], t):
                    used[i] = True
                    order.append(i)
                    break
            else:
                raise RuntimeError("moved text not found in jsonl: %r" % t)
    checks.repin_labels(rows, order)
    moved = []
    for pos, i in enumerate(order):
        h = int(packed_his[pos], 16)
        rows[i]["c"] = [(h >> 41) & 0xF, (h >> 45) & 0x1, (h >> 46) & 0x7,
                        (h >> 49) & 0x7, (h >> 52) & 0x3F]
        moved.append(rows[i])
    _write_jsonl(path, header, moved)
    out_cubin = os.path.join(workdir, "moved.cubin")
    _apply(proj, out_cubin, os.path.join(workdir, "redump_mv"))
    try:
        checks.verify_encoded_targets(out_cubin, expected_texts)
        checks.verify_encoded_ctrl(out_cubin, packed_his)
    except Exception:
        _discard(out_cubin)        # a failed self-check is a REJECTION
        raise
    return out_cubin


def emit_dual_path(record, cubin, out_dir, arch=None):
    """Emit a `dualpath.plan_dual_path` record: stage-1 apply, scheduler plan on the assembled
    kernel, stage-2 c-field projection from a pristine re-dump, then the fail-closed gates. Any
    failure refuses `schedule_gate_failed` and writes no final cubin: the bytes reach it only by the
    last rename, so an earlier emission's verified output stays as it was. Emission fields are reset
    first so a failed re-emit keeps no stale ones, and the record never names that output."""
    rdual, _checks = _regflow()
    if record["refused"]:
        raise ValueError("cannot emit a refused plan")
    for k in ("cubin", "project", "layout_rows"):
        record.pop(k, None)
    record["scheduler"] = None
    record["gates"] = {}
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(out_dir, "stage1")
    shutil.rmtree(work, ignore_errors=True)    # re-emit safe
    final = os.path.join(out_dir, "dual_%s.cubin" % record["mode"])
    tmp_final = os.path.join(work, "final.cubin")
    try:
        return _emit_stages(record, cubin, arch, work, final, tmp_final)
    except Exception as exc:
        # any stage raising is a reason-coded refusal, never a leak
        if os.path.exists(tmp_final):
            os.remove(tmp_final)
        return rdual.refuse(record, "schedule_gate_failed",
                             {"emit_error": repr(exc)})


def _costmodel_record(record, cubin, arch, plan):
    """The advisory cost record (term A x w_mem + term B) from one conservative schedule of the
    original; any failure leaves the field absent."""
    rdual, _checks = _regflow()
    try:
        tr = record.get("traffic")
        if tr and tr["n_loads_before"]:
            _p0, kerns0, err0 = rdual.parse_cubin(cubin)
            if not err0 and len(kerns0) == 1:
                plan0, _why0 = rdual.schedule_plan(arch, kerns0[0])
                if plan0 is not None and sum(plan0["stalls"]) > 0:
                    c0 = sum(plan0["stalls"])
                    c1 = record["scheduler"]["cycles"]
                    # term B: discount the branchy fixup block by path
                    # frequency, or its stall weight inverts the mode ranking
                    fixup_sum = 0
                    fx = (record.get("layout_rows") or {}).get("fixup_rows")
                    if record["mode"] == "branchy" and fx:
                        st = plan["stalls"]
                        fixup_sum = sum(st[r] for r in fx
                                        if 0 <= r < len(st))
                        stall_pct = rdual.effective_branchy_stall_delta(
                            c1, c0, fixup_sum)
                    else:
                        stall_pct = 100.0 * (c1 - c0) / c0
                    record["costmodel"] = rdual.score_traffic(
                        tr["n_loads_before"], tr["n_loads_removed"],
                        stall_pct)
                    record["costmodel"]["baseline_cycles"] = c0
                    record["costmodel"]["moved_cycles"] = c1
                    record["costmodel"]["fixup_stall_discounted"] = fixup_sum
                    record["costmodel"]["fixup_path_freq"] = \
                        rdual.FIXUP_PATH_FREQ_DEFAULT
    except Exception:  # noqa: BLE001 - advisory: the field stays absent
        pass


def _emit_stages(record, cubin, arch, work, final, tmp_final):
    """The emission stages proper (fail-closed wrapper in the caller)."""
    rdual, checks = _regflow()
    proj1 = os.path.join(work, "proj")
    interim = os.path.join(work, "interim.cubin")

    # stage 1: pristine dump -> transformed rows -> interim cubin
    _dump(cubin, proj1)
    path1 = _find_jsonl(proj1)
    header, rows = _read_jsonl(path1)
    new_rows, idx = rdual.build_rows(record, header, rows)
    _write_jsonl(path1, header, new_rows)
    _apply(proj1, interim, os.path.join(work, "redump1"))
    rdual.verify_interim_listing(interim, new_rows, idx)
    record["layout_rows"] = idx

    # stage 2: scheduler plan on the assembled interim kernel, read against ptxas's own program
    _path, kernels, err = rdual.parse_cubin(interim)
    if err or len(kernels) != 1:
        raise RuntimeError("parse_cubin(interim): %s" % (err or kernels))
    kern = kernels[0]
    arch = arch or kern.get("arch")
    _p0, kerns0, err0 = rdual.parse_cubin(cubin)
    if err0 or len(kerns0) != 1:
        raise RuntimeError("parse_cubin(original): %s" % (err0 or kerns0))
    plan, why = rdual.checked_plan(arch, kern, "dualpath_emit",
                                    ptxas=rdual.ptxas_program(kerns0[0], kern, new_rows))
    if plan is None:
        rdual.refuse(record, "schedule_gate_failed", why)
        return record
    record["scheduler"] = {
        "arch": arch, "cycles": sum(plan["stalls"]),
        "hazards": 0, "barrier_hazards": 0,
        "n_insts": len(plan["stalls"]),
    }
    _costmodel_record(record, cubin, arch, plan)

    # project the plan into a pristine re-dump (c fields only)
    proj2 = os.path.join(work, "proj2")
    _dump(interim, proj2)
    path2 = _find_jsonl(proj2)
    header2, rows2 = _read_jsonl(path2)
    _project_plan(rows2, plan)
    _write_jsonl(path2, header2, rows2)
    _apply(proj2, tmp_final, os.path.join(work, "redump2"))
    # word-level self-check: the ELF's control fields must equal the plan
    checks.verify_encoded_ctrl(tmp_final, checks.plan_packed_his(plan),
                               context="dualpath_emit")

    # gate 2: path-exact barrier verification on a temp copy; the bytes reach
    # `final` only by the atomic rename, so any failure leaves no cubin
    try:
        blocking, note = rdual.verify_barriers_gate(tmp_final)
    except Exception as exc:  # noqa: BLE001 - reason-coded below
        _discard(tmp_final)   # rejected bytes never linger (codex G4)
        rdual.refuse(record, "schedule_gate_failed",
                      {"verify_barriers_error": repr(exc)})
        return record
    record["gates"]["scheduler"] = "verified"
    record["gates"]["verify_barriers"] = note
    if blocking != 0:
        _discard(tmp_final)   # rejected bytes never linger (codex G4)
        rdual.refuse(record, "schedule_gate_failed",
                      {"verify_barriers_blocking": blocking, "note": note})
        return record
    os.replace(tmp_final, final)
    record["project"] = proj2
    record["cubin"] = final
    return record


def _print_json(obj):
    json.dump(obj, sys.stdout, sort_keys=True, indent=1)
    sys.stdout.write("\n")


def _cmd_dual_path(args, plan_args):
    rdual, _checks = _regflow()
    arch_args = ["--arch", args.arch] if args.arch else []
    out = rdual.cli_query(["dual-path", "--cubin", args.cubin, *arch_args, *plan_args])
    if not out["result"]["refused"]:
        emit_dual_path(out["result"], args.cubin, args.out, arch=args.arch or out["arch"])
    _print_json(out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="regflow's editor-driving half")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dual = sub.add_parser("dual-path", help="plan a dual-path load group and emit its gated cubin; "
                                            "every other argument goes to regflow's "
                                            "`cli.py dual-path`")
    dual.add_argument("--cubin", required=True)
    dual.add_argument("--out", required=True, metavar="DIR",
                      help="write the transformed project and the gated cubin here")
    dual.add_argument("--arch", default=None,
                      help="scheduler arch (default: the kernel's arch)")
    args, rest = ap.parse_known_args(argv)
    return _cmd_dual_path(args, rest)


if __name__ == "__main__":
    sys.exit(main())
