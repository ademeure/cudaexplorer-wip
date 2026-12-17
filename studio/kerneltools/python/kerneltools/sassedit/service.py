"""Payload in, payload out: the SASS edits the MCP ``sass_*`` tools run on cubin bytes they were sent
(their wire is pinned by tests/mcp/golden/pairs/s[alrz]_*.json). Every write goes through
cuda-edit; a host without it refuses in words. The Modal images carry it when `make modal-bins`
fetched it (`modal_shared._add_sass_assembler`)."""
from __future__ import annotations

import base64
import tempfile

from kerneltools.sassedit import analyze as _analyze
from kerneltools.sassedit import cubin as _cubin


def invoke(argv, *, session=None, unsafe_measured=None, parser=None, result=None, errors="result"):
    """Run a parsed verb on one explicit result. ``errors`` keeps the boundary's policy: the API
    normalizes known refusals, the CLI raises, batch steps keep their envelope."""
    from kerneltools.sassedit import api, cli, sched, session as sessions
    from rsi_core.idwalk import Unusable
    import json
    import sys

    if unsafe_measured is not None and not sched.is_grant(unsafe_measured):
        raise TypeError("unsafe_measured takes a grant (kerneltools.sassedit.unsafe_grant), "
                        "not %r" % (unsafe_measured,))
    if errors not in ("result", "raise", "batch"):
        raise ValueError("unknown operation error policy: %r" % errors)
    argv = [str(a) for a in argv]
    result = result if result is not None else api.VerbResult(argv=argv, rc=0)
    # one verb is a batch of its own unless a workflow batch is open (cli.run_batch_plan): a
    # request that keeps nothing memoizes within it and keeps nothing after it, its Session included
    with sessions.request_batch(), sessions.operation(result), \
            sessions.allow_unsafe(unsafe_measured), sessions.bound(session):
        cli._tools._set_active_sm(None)
        try:
            if "--help-all" in argv:
                cli.build_parser(show_all=True).print_help()
                return result
            if parser is None:
                workflow = bool(argv) and argv[0] in cli.ALL_COMMANDS and argv[0] not in cli.EDIT_COMMANDS
                parser = cli.build_parser(edit_verbs=not workflow)
            parsed = parser.parse_args(argv)
            code = cli._edit_cli.run_command(parsed) if hasattr(parsed, "fn") else parsed.func(parsed)
            result.rc = int(code or 0)
        except SystemExit as exc:
            if errors == "raise":
                raise
            if exc.code and not isinstance(exc.code, int):
                sessions.emit(exc.code, file=sys.stderr)
                sessions.note_error(ValueError(str(exc.code)))
            result.rc = exc.code if isinstance(exc.code, int) else 1
        except Exception as exc:
            # a known refusal, a missing or stale libidwalk among them, is a result saying why
            if errors == "raise" or (errors == "result" and not isinstance(
                    exc, (OSError, ValueError, json.JSONDecodeError, Unusable))):
                raise
            sessions.note_error(exc)
            sessions.emit((f"{type(exc).__name__}: {exc}" if errors == "batch" else str(exc)),
                          file=sys.stderr)
            result.rc = 1
        finally:
            cli._tools._set_active_sm(None)
        if result.rc and result.error is None:
            result.error = "exit %s" % result.rc
    return result


def decode_cubin_b64(cubin_b64: str, max_bytes: int) -> bytes:
    """Validate one b64 cubin: type, encoded size (before the decode), strict base64, decoded size, ELF
    magic, and a little-endian ELF64 header whose machine is CUDA's."""
    if not isinstance(cubin_b64, str):
        raise ValueError(f"cubin_b64 must be str (base64), got {type(cubin_b64).__name__}")
    if len(cubin_b64) > max_bytes * 2:
        raise ValueError(
            f"cubin_b64: encoded base64 too large ({len(cubin_b64)} bytes, "
            f"max {max_bytes * 2})")
    try:
        data = base64.b64decode(cubin_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"cubin_b64: invalid base64: {exc}") from exc
    if len(data) > max_bytes:
        raise ValueError(f"cubin_b64: too large ({len(data)} bytes, max {max_bytes})")
    if len(data) < 4 or data[:4] != b"\x7fELF":
        raise ValueError(
            "cubin_b64: decoded bytes don't start with ELF magic (\\x7fELF) "
            "— not a valid cubin")
    if len(data) < 64:
        raise ValueError(f"cubin_b64: {len(data)} bytes is shorter than an ELF64 header "
                         "(64 bytes) — not a valid cubin")
    # Every cubin is ELFCLASS64 (EI_CLASS 2) and little-endian (EI_DATA 1); the header fields read
    # below, the machine among them, mean what they say only then.
    if data[4] != 2 or data[5] != 1:
        raise ValueError(f"cubin_b64: the ELF header says EI_CLASS {data[4]}, EI_DATA {data[5]}, "
                         "but a CUDA cubin is a little-endian ELF64 (EI_CLASS 2, EI_DATA 1) "
                         "— not a valid cubin")
    # An ELF of another machine, such as a host object or binary that holds cubins, is not a cubin.
    machine = int.from_bytes(data[18:20], "little")
    if machine != _cubin.EM_CUDA:
        raise ValueError(f"cubin_b64: the ELF is for machine {machine}, not a CUDA cubin "
                         f"(machine {_cubin.EM_CUDA}); extract the cubin from a host binary "
                         "first (cuobjdump -xelf all)")
    return data


def disasm_bytes(data: bytes, kernel) -> str:
    """nvdisasm -c listing of these bytes, or '' when it cannot run."""
    return disasm_bytes_why(data, kernel)[0]


def disasm_bytes_why(data: bytes, kernel) -> "tuple[str, str]":
    """:func:`disasm_bytes` and, when the listing is empty, why."""
    from kerneltools.sassedit import edit_cli as _edit_cli
    return _edit_cli._disasm_text_why(None, kernel, data=data)


def _listing_or_refuse(data: bytes, kernel, missing: str) -> str:
    """The listing, or a ValueError saying why none: ``missing`` without nvdisasm, else nvdisasm's own
    failure."""
    from kerneltools.sassedit import edit_cli as _edit_cli
    sass, why = disasm_bytes_why(data, kernel)
    if sass:
        return sass
    nv = _edit_cli.nvdisasm_bin()
    if nv is None or why.startswith("nvdisasm not found"):
        raise ValueError(missing)
    raise ValueError(
        f"nvdisasm could not disassemble this cubin on this server ({nv}): "
        f"{why or 'it printed nothing'}. If `nvdisasm -c` from CUDA 13.4 reads "
        "the same cubin on your machine, the server's nvdisasm is at fault: "
        "tell its operator (server_status names the deploy)")


def decode_back_ok(new_bytes: bytes, kernel, intended) -> bool:
    """Every patched slot disassembles to the plan's text (assembler drift, slot mapping), GPU-free."""
    from kerneltools.sassedit import reschedule as _rs
    sass2 = disasm_bytes(new_bytes, kernel)
    if not sass2:
        return False
    return not _rs.decode_back_mismatches(new_bytes, kernel, intended, sass2)


def cubin_arch(data: bytes, arch: str | None, need_tables: bool = True, why: str | None = None) -> str:
    """The cubin's own ELF SM; an explicit arch must agree (E3-08: an sm_103a cubin read with sm_100a
    tables was silent), and a cubin without one needs it, since an MCP reply cannot announce a default."""
    resolved, assumed = _analyze.resolve_cubin_arch(arch, data, need_tables=need_tables, why=why)
    if assumed:
        raise ValueError("the cubin has no readable ELF arch; pass arch "
                         f"(known: {sorted(_analyze.KNOWN_ARCHES)})")
    return resolved


# a law status that stands for a measured issue interval
_MEASURED = frozenset({"CONFIRMED", "measured"})
_NO_DATA_ORDER = ("pipe_class", "throughput_stall", "dependent_latency", "min_elapsed_cycles")


# a per-SM cadence is this many times the per-SMSP interval describe() reports
_SMSPS_PER_SM = 4


def _smsp_interval(cad: dict) -> float:
    """The law's cadence as cycles per op per SMSP. A shared per-SM unit (sm_120a DFMA 16 cy/op/SM) makes
    each SMSP wait 4x at the occupancy the stall assumes (DFMA 64)."""
    v = float(cad["value"])
    return v * _SMSPS_PER_SM if cad.get("unit") == "cy/op/SM" else v


def _timing_overlay(out: dict, arch: str) -> dict:
    """Overlay the timing law's record on describe()'s table answer, NVIDIA's contract first;
   the July tables stay as a labelled ``fallback``. Idempotent."""
    from kerneltools.sassedit import timing_source as ts
    rec = ts.record(arch, out["opcode"])
    m = ts.merge_safe_stall(rec, out["safe_stall"], out["safe_stall_basis"])
    out["safe_stall"], out["safe_stall_basis"] = m["safe_stall"], m["safe_stall_basis"]
    out["safe_stall_source"], out["fallback"] = m["safe_stall_source"], m["fallback"]
    th = ts.throughput(rec, out["throughput_stall"])
    out["throughput_stall"], out["throughput_source"] = th["throughput_stall"], th["throughput_source"]
    if th["throughput_source"] == "law":
        cad = rec["cadence"]
        out["issue_interval_cy"] = _smsp_interval(cad)
        out["throughput_stall_capped"] = _smsp_interval(cad) > 15
        out["throughput_stall_measured"] = cad.get("status") in _MEASURED
        out["law_cadence"] = {"value": cad["value"], "unit": cad.get("unit")}
    un = th.get("law_unapplied")
    if un and th["throughput_source"] != "law":
        if "on one warp" in str(un.get("status")):
            # a one-warp cadence is information beside the default, never the default (owner)
            out["law_one_warp_stall"], out["law_one_warp_status"] = un["throughput_stall"], un["status"]
        elif out.get("law_throughput_stall_inferred") is None:
            # an unmeasured cadence below the table's stall: information only (owner)
            out["law_throughput_stall_inferred"] = un["throughput_stall"]
            out["law_throughput_stall_inferred_status"] = un["status"]
    if th["throughput_stall"] is None:
        # a tombstoned table stall (T18 MEMBAR) takes its interval with it
        out["issue_interval_cy"] = None
        out["throughput_stall_capped"] = out["throughput_stall_measured"] = False
    if rec["status"] == "contract":
        out["dependent_latency_stall"] = rec["worst"]["floor"]
        out["dependent_latency_estimated"] = False
    m = ts.mma_cycles(rec) if rec["status"] == "fixed-over-15" and rec["contract"] else None
    if m is not None:
        # a row NVIDIA's contract does not cover is None (ts.mma_cycles)
        out["mma_result_cycles"] = m
    out["timing"] = ts.compact(rec)
    if rec.get("source") and rec["source"] not in out["evidence"]:
        out["evidence"] = out["evidence"] + [rec["source"]]
    nd = set(out["no_data"])
    if out["safe_stall"] is not None or out["safe_stall_basis"] in (
            "scoreboard", "fixed-over-15", "control"):
        nd.discard("dependent_latency")
    elif out["safe_stall_basis"] == "contract-unknown":
        nd.add("dependent_latency")  # the law observed a spacing: no contract, no safe latency
    if out["throughput_stall"] is not None:
        nd.discard("throughput_stall")
    elif out["safe_stall_basis"] != "control":
        nd.add("throughput_stall")  # a tombstoned table value is no answer
    out["no_data"] = [k for k in _NO_DATA_ORDER if k in nd] + sorted(nd - set(_NO_DATA_ORDER))
    return out


def lookup(opcode: str, arch: str) -> dict:
    """Pipe, throughput-stall and safe-stall data for one opcode on ``arch``, NVIDIA's contract first.
   ``timing`` is the law's ``kbox-timing@1`` record. ``safe_stall`` is a
    number only where a dependent latency stands behind it (``safe_stall_source`` says whose);
    ``safe_stall_basis`` says why it is null (scoreboard, no-data, contract-unknown, control,
    fixed-over-15), ``no_data`` names the missing facts. An opcode the schema lacks refuses, naming the
    nearest real forms."""
    _analyze._require_known_arch(arch)
    if not isinstance(opcode, str) or not opcode.strip():
        raise ValueError("opcode must be a non-empty string, e.g. 'DFMA'")
    absent = _analyze.absent_from_schema(opcode, arch)
    if absent is not None:
        raise ValueError(_analyze.not_in_schema_message(opcode, arch, absent))
    out = _timing_overlay({"opcode": opcode.strip(), "arch": arch,
                           **_analyze.describe(opcode.strip(), arch)}, arch)
    if out["safe_stall_basis"] == "no-data" and all(
            out[k] is None for k in ("pipe_class", "throughput_stall",
                                     "dependent_latency_stall")):
        # FOOBAR and an unmeasured real opcode (DEPBAR, ULDC) look alike here: say so
        out["note"] = (f"no measured or derived data for {opcode.strip()!r} on "
                       f"{arch}: either unmeasured or not a SASS opcode")
    return out


def analyze(data: bytes, kernel, arch, max_rows) -> dict:
    """Read-only disassembly with control bits, hazards and predicate advisories. ``hazards`` are the
    scheduler of record's verify findings (None with ``hazards_error`` when it cannot run);
    ``table_hazards`` are per-opcode hints, not a verdict."""
    max_rows = max(1, min(int(max_rows), 4096))
    # an arch without kbox's tables shows those columns empty
    arch = cubin_arch(data, arch, need_tables=False)
    sass = _listing_or_refuse(data, kernel, (
            "nvdisasm is unavailable on this server (see "
            "server_status.capabilities.sass_analyze) — run this tool on a "
            "deploy with the CUDA toolkit, or disassemble locally"))
    from kerneltools.sassedit import edit_cli as _edit_cli
    rows, note, _vh, hazard_keys = _edit_cli.analysis(sass, data, kernel, arch)
    return {"arch": arch, **({"tables_note": note} if note else {}),
            "n_instructions": len(rows),
            "rows": rows[:max_rows], "truncated": len(rows) > max_rows, **hazard_keys}


_RESCHEDULE_LABEL_ERROR = "The verdict store could not confirm the below_contract label for this reschedule."


def verdict_of(new: bytes, data: bytes, tool: str | None, kinds=(), applied=None,
                why: str | None = None, *, sched=None) -> dict:
    """The verdict store's word on returned bytes. Pass tool=None if already recorded. Only apply-project
    records an edit verified (``applied`` is its ``verdict`` fact); ``why`` is a non-verifying tool's
    reason. A reschedule needs a store for any required warning. A request that keeps nothing
    (rsi_core.serve_mode.keep_nothing) records only inside a serve owner's temporary directory,
    when one exists; otherwise the verdict is only read and returned."""
    from rsi_core import serve_mode
    from rsi_core.idwalk import Unusable
    from kerneltools.sassedit import verdict as _v
    keep = _v._can_record()
    temporary = keep and serve_mode.keep_nothing()
    audit = got = None
    try:
        # A reschedule must also check for required warnings when recording is disabled.
        if tool is not None and (keep or sched is not None):
            _v.record_write(new, kinds=kinds, inputs=[data], tool=tool, sched=sched)
        if temporary and "below_contract" not in kinds and not (sched or {}).get("below_contract"):
            # A person's previous call left no records. Judge the actual output, including
            # untouched kernels. Only a violation can add evidence to this call's store.
            arch = _analyze.cubin_sm(new)
            if arch:
                audit = _v.contract_audit(new, arch, keep=False)
                if audit["state"] == "unsafe":
                    _v.record_write(new, kinds=["below_contract"], sites=audit.get("sites"),
                                    inputs=[data], tool="contract audit")
        got = _v.lookup(new)
        if keep and why and got["state"] != "verified":
            _v.record_why(new, why)
        out = {"state": got["state"], "line": _v.describe(got), "header": _v.header(got)}
    except (OSError, ValueError, Unusable) as e:   # a libidwalk that cannot walk says its fix
        # The fallback below can report a warning even when the store failed to keep it.
        unrecorded = isinstance(e, _v._UnrecordedLowering)
        if sched is not None and unrecorded:
            raise ValueError(_RESCHEDULE_LABEL_ERROR) from e
        below = (unrecorded or "below_contract" in kinds
                 or (audit or {}).get("state") == "unsafe" or (got or {}).get("state") == "below_contract"
                 or (applied or {}).get("state") == "below_contract")
        state = "below_contract" if below else "unverified"
        got, out = None, {"state": state, "line": "%s (verdict store: %s)" % (state, e)}
    if out["state"] != "verified":
        own = (applied or {}).get("unverified_why") or why
        try:
            ex = _v.explain(got) if got is not None else None
        except OSError:
            ex = None
        if ex is None or (own and ex["why"] == _v.NO_RECORD):
            # the store did not keep the apply's reason
            from kerneltools.sassedit.apply import _why_hint
            ex = _v.explain(got or {"state": out["state"]}, why=own or None, hint=_why_hint(own))
        out.update(ex)
        unavailable = (audit or {}).get("state") not in ("clean", "unsafe")
        if temporary and unavailable and out["state"] != "below_contract":
            out["line"] += " (this call has no history to rule out an earlier below_contract edit)"
    return out


def _sched_reply(rep: dict) -> dict:
    """The reply's ``sched`` object: the preset and where it came from, beside the engine and tier."""
    return {k: v for k, v in (rep.get("sched") or {}).items() if k != "notes"}


def reschedule(data: bytes, kernel, arch, rename, regcount, max_threads, region, force, *,
               sched=None, sched_default=None) -> dict:
    """Rename + reschedule a straight-line region, the scheduler of record filling control; a no-op
    answers applied=False. ``sched`` is the call's preset, ``sched_default`` the server's global
    setting ``(spelling, via)``; the reply's ``sched`` says what ran and where it came from."""
    from kerneltools.sassedit import reschedule as _rs
    from kerneltools.sassedit.edit_cli import WHY_RESCHEDULE
    arch = (_rs.hardware_arch(arch, data) if (sched or "").strip() == "hardware"
            else cubin_arch(data, arch, why=WHY_RESCHEDULE))
    sass = _listing_or_refuse(data, kernel, (
            "nvdisasm is unavailable on this server (see "
            "server_status.capabilities.sass_reschedule) — run on a deploy "
            "with the CUDA toolkit, or reschedule locally"))
    reg = None
    if region is not None:
        if (not isinstance(region, (list, tuple)) or len(region) != 2
                or not all(isinstance(x, int) for x in region)):
            raise ValueError("region must be [lo, hi] instruction indices")
        reg = (region[0], region[1])
    new_bytes, rep = _rs.reschedule(
        data, sass, kernel=kernel, arch=arch, rename=rename,
        regcount=regcount, region=reg, max_threads=max_threads, force=force,
        sched=sched, sched_default=sched_default)
    schedule = _sched_reply(rep)
    resp: dict[str, object] = {"arch": arch, "applied": bool(rep.get("applied", True)),
                               **_rs.report_counts(rep), "sched": schedule,
                               # the register budget, and for a whole-kernel plan its runs and cycles
                               **({"plan": rep["plan"]} if rep.get("plan") else {})}
    if not resp["applied"]:
        resp["reason"] = rep["reason"]
        return resp
    if not decode_back_ok(new_bytes, kernel, rep["intended"]):
        # never hand back a cubin that fails the gate
        raise ValueError(
            "decode-back gate FAILED: a patched slot does not disassemble "
            "to the planned text — refusing to return the cubin (report "
            "this; it indicates assembler drift for this kernel's forms)")
    # what each check covered
    resp["schedule"] = (rep.get("verification") or {}).get("schedule")
    resp["decode_back_gate"] = "PASS"
    lowered = schedule.get("below_contract")
    verdict = verdict_of(
        new_bytes, data, "sass_reschedule", ["forced"] if force else [],
        sched=schedule,
        why=None if lowered else "sass_reschedule's output is never recorded verified (only a compile "
            "or a KernelBox apply-project edit is); its own schedule check is in "
            "`schedule`")
    if lowered and verdict["state"] != "below_contract":
        raise ValueError(_RESCHEDULE_LABEL_ERROR)
    resp["verdict"] = verdict
    resp["cubin_b64"] = base64.b64encode(new_bytes).decode("ascii")
    if rep["regcount"]:
        baseline = _rs.set_regcount_bytes(data, rep["regcount"], kernel)
        resp["baseline_cubin_b64"] = base64.b64encode(baseline).decode("ascii")
        resp["baseline_verdict"] = verdict_of(baseline, data, "sass_reschedule baseline")
        resp["warning"] = (
            "STATIC plan — validate BIT-EXACT outputs on hardware before "
            "trusting it: A/B `cubin_b64` against `baseline_cubin_b64` (the "
            "regcount-bumped original — fair comparison) via run_cubin, "
            "and require identical outputs.")
    else:
        resp["warning"] = (
            "STATIC plan — validate BIT-EXACT outputs on hardware before "
            "trusting it: A/B `cubin_b64` against the original via "
            "run_cubin, and require identical outputs.")
    return resp


def span_control(span) -> dict:
    """The control fields a span pins an inserted row to, e.g. ``{S4 W1}``: ``S`` stall (required), ``Y``
    may yield, ``W``/``R`` write/read scoreboard, ``B`` the waited set; a leading ``!`` is accepted.
    Stall 0 and 12-15 without ``Y`` have no encoding and refuse."""
    from kerneltools.sassedit import text as _text
    if not isinstance(span, str) or not span.strip():
        raise ValueError("span must be a control span string, e.g. '{S4 W1}'")
    control, _pinned = _text.parse_ctrl_span(span, where="span")
    if "stall" not in control:
        raise ValueError(f"span {span!r} needs S<0-15>: a pinned row spells its stall "
                         "(omitted W/R/B mean none)")
    full = {"wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0, **control}
    if full["yield"] == 1 and (full["stall"] == 0 or full["stall"] >= 12):
        raise ValueError(f"span {span!r}: S{full['stall']} without Y has no encoding "
                         "(stall 0 and 12-15 must yield); add Y")
    return full


def resize(data: bytes, kernel, insert_at, sass, delete_at, expect, stall,
           yield_flag, wr_barrier, rd_barrier, wait_mask, *, lock,
           span=None, allow_hazard=False, sched=None, sched_default=None) -> dict:
    """Insert SASS before ``insert_at`` or delete ``delete_at`` under the caller's ``lock``. ``span``
    pins the inserted rows' control (the raw fields are the older spelling). Pinned rows pass the hazard
    gate unless ``allow_hazard``, which returns the findings in ``hazards``. The result passes the
    nvdisasm oracle gate or the call refuses. ``sched`` is an insert's preset and ``sched_default`` the
    server's global setting ``(spelling, via)``; the reply's ``sched`` says what ran and where it came
    from, and a lowering's label."""
    from kerneltools.sassedit import edit_cli as _edit_cli, resize as _resize
    if (insert_at is None) == (delete_at is None):
        raise ValueError("pass exactly one of insert_at / delete_at")
    if span is not None:
        if delete_at is not None:
            raise ValueError("span only applies with insert_at — delete keeps the "
                             "surviving rows' control words exactly")
        if any(v is not None for v in (stall, yield_flag, wr_barrier, rd_barrier, wait_mask)):
            raise ValueError("pass span or the raw control fields (stall/yield_flag/"
                             "wr_barrier/rd_barrier/wait_mask), not both")
        c = span_control(span)
        stall, yield_flag, wr_barrier, rd_barrier, wait_mask = (
            c["stall"], c["yield"], c["wr_barrier"], c["rd_barrier"], c["wait_mask"])
    lines: list[str] = []
    if insert_at is not None:
        if isinstance(sass, str) and sass.strip():
            lines = [sass]
        elif (isinstance(sass, list) and sass and all(isinstance(s, str) and s.strip() for s in sass)):
            lines = sass
        else:
            raise ValueError(
                "insert_at needs sass: one SASS string or a non-empty list "
                "of them, e.g. 'NOP' or ['NOP', 'NANOSLEEP 0x40']")
    else:
        # delete takes no insert-side arguments: ignoring them would misreport what was applied
        if sass is not None:
            raise ValueError("sass only applies with insert_at")
        if any(v is not None for v in (stall, yield_flag, wr_barrier, rd_barrier, wait_mask)):
            raise ValueError(
                "control fields (stall/yield_flag/wr_barrier/rd_barrier/"
                "wait_mask) only apply with insert_at")
        if sched is not None:
            raise ValueError("sched only applies with insert_at — a delete uses the global "
                             "scheduling preset")
    with tempfile.NamedTemporaryFile(prefix="kbox_resize_in_", suffix=".cubin") as f:
        f.write(data)
        f.flush()
        with lock:
            new_bytes, info = _resize.resize_cubin(
                f.name, insert_at=insert_at, sass_lines=lines, delete_at=delete_at,
                kernel=kernel, expect=expect, stall=stall, yield_=yield_flag,
                wr_barrier=wr_barrier, rd_barrier=rd_barrier, wait_mask=wait_mask,
                allow_hazard=bool(allow_hazard), mcp=True, sched=sched,
                sched_default=sched_default)
    # fail-closed oracle gate. The apply already judged these bytes when its ``gate`` fact names their
    # sha; a rerun could only fail to run, which the verdict store must not hear
    bad = None
    if not _edit_cli.gated_by(info.get("oracle_gate"), new_bytes):
        bad = _edit_cli.oracle_gate_bytes(new_bytes)
    if bad:
        raise ValueError(
            "nvdisasm rejects the resized encoding — refusing to return the "
            "cubin: " + bad)
    warning = ("resized cubin — A/B-validate outputs on hardware "
               "(run_cubin, or `sass_edit_cli ab` locally) before trusting it")
    raised = info.get("regcount_raised") or []
    if raised:
        # the apply raised the declared register count (regbudget.py): say it first
        from kerneltools.sassedit import regbudget as _rb
        warning = "; ".join(_rb.describe(raised)) + ". " + warning
    return {"op": info["op"], "idx": info["idx"], "kernel": info["kernel"],
            "n_instructions_before": info["n_before"],
            "n_instructions_after": info["n_after"],
            "retargeted_branches": info["retargeted_branches"],
            "scheduling": info["scheduling"],
            # the preset that ran, where it came from, and a lowering's label
            "sched": info.get("sched") or {},
            "sched_raised": info.get("sched_raised") or [],
            **({"sched_law_kept": info["sched_law_kept"]} if info.get("sched_law_kept") else {}),
            **({"inserted_rows": info["inserted_rows"]} if info.get("inserted_rows") else {}),
            **({"inserted_rows_omitted": info["inserted_rows_omitted"]}
               if info.get("inserted_rows_omitted") else {}),
            **({"nop_pads": info["nop_pads"]} if info.get("nop_pads") else {}),
            **({"hazards": info["hazards"]} if info.get("hazards") else {}),
            # an allow_hazard write whose walk stopped at its visit cap
            **({"hazards_unchecked": info["hazards_unchecked"]}
               if info.get("hazards_unchecked") else {}),
            # with no findings let through, the bytes are what a strict call returns
            "verdict": verdict_of(new_bytes, data, "sass_resize",
                                   _resize.edit_kinds(info, allow_hazard),
                                   applied=info.get("verdict") or {}),
            **({"regcount": [{k: r[k] for k in ("kernel", "before", "after", "register",
                                                  "row", "occupancy")} for r in raised]}
               if raised else {}),
            "cubin_b64": base64.b64encode(new_bytes).decode("ascii"),
            "warning": warning}


def _trial_hint(available, want):
    if want is not None or not available:
        return {}
    return {"force_words_available": True,
            "hint": "For an unverified trial, keep all original slots and set force_words to true. "
                    "Omit check_only, sched and ctrl_mode. Use RAW=0x followed by 32 hex digits for a whole word."}


def _control_feedback(info, want):
    """Tell an agent when the requested controls differ from the apply's controls."""
    from kerneltools.sassedit import textedit as _textedit
    effects = _textedit._control_effects(info)
    if not effects:
        return _trial_hint(info.get("force_words_available"), want)
    notes = []
    if "spans_ignored" in effects:
        notes.append(f'Automatic scheduling ignores edited control spans ({effects["spans_ignored"]} here). '
                     'Use ctrl_mode="pins" to pin those rows.')
    if "pinned_rows_changed" in effects:
        notes.append("The scheduler changed pinned controls. Compare written and shipped in pinned_rows_changed.")
    trial = _trial_hint(info.get("force_words_available", info.get("fixed_layout")), want)
    if trial:
        notes.append(trial["hint"])
    return {**effects, **trial, "hint": " ".join(notes)}


def textedit(data: bytes, text, *, kernel=None, dump_only=False, ctrl=False, ctrl_mode="auto",
             check_only=False, vsass=None, allow_hazard=False, lock, sched=None,
             sched_default=None, force_words=False) -> dict:
    """A whole-function text edit of a cubin under the caller's ``lock``, the MCP form of ``kbox sass
    text-edit``. ``dump_only`` returns the kernel's editable text stamped with the cubin's sha256; an
    edit sends that text back changed, keeping the stamp. Virtual registers (V0, D0, Q0, UV0, VP0,
    ``.vreg`` names, ``.set``/``.repeat``) get physical ones first through ``kerneltools.vsass_edit``,
    with ``vsass`` its options (on_pressure, precise, dry_run). New and
    changed rows get control words from the scheduler of record, and the result passes the nvdisasm
    oracle gate or the call refuses. An explicit ``force_words=True`` instead returns a fixed-size
    experiment, preserving its controls and reporting the checks as findings."""
    from kerneltools import vsass as _vsass
    from kerneltools import vsass_edit as _vsass_edit
    from kerneltools.sassedit import edit_cli as _edit_cli, resize as _resize, textedit as _textedit
    if ctrl_mode not in _textedit.CTRL_MODES:
        raise ValueError("ctrl_mode %r is not one of %s" % (ctrl_mode, "/".join(_textedit.CTRL_MODES)))
    opts = {} if vsass is None else vsass
    bad = _vsass_edit.check_options(opts)
    if bad:
        raise ValueError(bad)
    if type(force_words) is not bool:
        raise ValueError("force_words must be true or false")
    if force_words:
        from kerneltools.sassedit import force_words as experiment
        experiment.require_apply(ctrl_mode, check_only or dump_only or opts.get("dry_run"), None, sched)
    if check_only and opts.get("dry_run"):
        raise ValueError("check_only and vsass.dry_run are one or the other")
    if sched is not None:
        from kerneltools.sassedit import sched as _sched
        _sched.parse_mode(sched, "sched")      # a bad preset is a bad request, not an edit refusal
    if dump_only and (text is not None or check_only or vsass is not None):
        raise ValueError("dump_only takes no text, check_only or vsass")
    if not dump_only and not (isinstance(text, str) and text.strip()):
        raise ValueError("pass the edited text (start from dump_only: true), or dump_only: true")
    with tempfile.NamedTemporaryFile(prefix="kbox_textedit_in_", suffix=".cubin") as f:
        f.write(data)
        f.flush()
        source = _textedit._EditInput(f.name)
        with lock:
            if dump_only:
                body, dinfo = _textedit.dump_kernel_text(f.name, kernel=kernel, ctrl=bool(ctrl))
                sha = _textedit._cubin_sha256(f.name)
                return {"ok": True, "op": "dump", "kernel": dinfo["kernel"],
                        "n_instructions": dinfo["n_instructions"], "base_sha256": sha,
                        "text": _textedit._stamp_base_sha(body, sha)}
            if not _BASE_SHA_LINE.search(text):
                # the cubin rides in each call, so only the stamp ties the text to it (KernelScope
                # refuses an apply without a base sha too)
                raise ValueError("the text has no '# base_sha256:' line: keep the line dump_only "
                                 "returns, so the [0xPC] rows are read against the cubin they "
                                 "came from")
            stale = _textedit._check_base_sha(text, f.name)
            if stale:
                raise ValueError(stale)
            virtual = _vsass.has_vsass_syntax(text)
            if kernel is None or virtual or opts.get("dry_run"):
                try:
                    kernel = _textedit._draft_kernel(source, kernel, data=data)
                except ValueError as exc:
                    if kernel is None:
                        raise
                    return {"ok": False,
                            "stage": "check" if check_only else
                                     "vsass" if opts.get("dry_run") else "apply",
                            "kernel": _edit_cli._cut(kernel), "error": str(exc)}
            report, want = None, None
            if virtual:
                try:
                    text, report, want = _vsass_edit.preprocess(f.name, kernel, text, opts)
                except _vsass.VsassError as e:
                    return {"ok": False, "stage": "vsass", "kernel": kernel, "error": str(e),
                            **({"code": e.code} if e.code else {}),
                            **({"line": e.line} if e.line is not None else {})}
            if opts.get("dry_run"):
                return {"ok": True, "op": "dry_run", "kernel": kernel, "text": text,
                        "vsass": report if report is not None else {"mapping": {}},
                        **({"regcount_patch": want} if want is not None else {})}
            vs = {"vsass": report} if report is not None else {}
            try:
                if check_only:
                    _none, info = _textedit.textedit_cubin(
                        source, text, kernel=kernel, ctrl_mode=ctrl_mode, check_only=True,
                        allow_hazard=bool(allow_hazard), sched=sched, sched_default=sched_default)
                    return {"op": "check", "kernel": kernel, **_check_answer(info["check"]),
                            "check": info["check"], **vs, **_control_feedback(info, want)}
                if force_words:
                    if want is not None:
                        raise ValueError("force_words needs a fixed register count")
                    new_bytes, info = experiment.from_text(f.name, text, kernel, data=data)
                    trial = verdict_of(new_bytes, data, None)
                    if trial["state"] == "verified":
                        raise ValueError("force_words could not confirm the unverified trial record")
                    trial.update(line=info["warning"] + " " + trial["line"],
                                 why="force_words preserved the requested bits",
                                 next="Compare the output with a known reference.")
                    return {"ok": True, "op": "apply", **info, **vs,
                            "verdict": trial,
                            "cubin_b64": base64.b64encode(new_bytes).decode("ascii")}
                new_bytes, info = _textedit.textedit_cubin(
                    source, text, kernel=kernel, ctrl_mode=ctrl_mode,
                    allow_hazard=bool(allow_hazard), sched=sched, sched_default=sched_default)
            except Exception as e:
                # the editor's words, as KernelScope's reply has them, with the registers the
                # virtual names got, so a refusal naming R21 can be read back to its V name
                return {"ok": False, "stage": "check" if check_only else "apply",
                        "kernel": kernel, "error": str(e), **vs,
                        **_trial_hint(getattr(e, "force_words_available", False), want)}
    new_bytes = _vsass_edit.stamp_regcount(new_bytes, want, info["kernel"])
    # fail-closed oracle gate, as sass_resize: the apply judged these bytes unless the count changed them
    bad = None
    if not _edit_cli.gated_by(info.get("oracle_gate"), new_bytes):
        bad = _edit_cli.oracle_gate_bytes(new_bytes)
    if bad:
        return {"ok": False, "stage": "oracle", "kernel": info["kernel"],
                "error": "nvdisasm rejects the edited encoding, so no cubin is returned: " + bad,
                **vs, **_trial_hint(info.get("fixed_layout"), want)}
    raised = info.get("regcount_raised") or []
    warning = "A/B-validate outputs on hardware (run_cubin) before trusting this cubin."
    if raised:
        from kerneltools.sassedit import regbudget as _rb
        warning = "; ".join(_rb.describe(raised)) + ". " + warning
    keep = ("n_before", "n_after", "added", "changed", "deleted", "retargeted_branches",
            "scheduled_rows", "sched_tier", "nop_pads", "seed_kept_rows", "pinned_rows", "hazards",
            "hazards_unchecked", "control_absorb", "defuse_warnings", "ctrl_rewritten_rows")
    return {"ok": True, "op": "apply", "kernel": info["kernel"],
            **{k: info[k] for k in keep if info.get(k)},
            "sched": info.get("sched") or {},
            **_control_feedback(info, want),
            **vs,
            **({"regcount_patch": want} if want is not None else {}),
            "verdict": verdict_of(new_bytes, data, "sass_textedit",
                                   _resize.edit_kinds(info, allow_hazard),
                                   applied=info.get("verdict") or {}),
            "cubin_b64": base64.b64encode(new_bytes).decode("ascii"),
            "warning": warning}


#: the stamp dump_only puts on the text's first line
_BASE_SHA_LINE = __import__("re").compile(r"^#\s*base_sha256:\s*[0-9a-fA-F]{64}\s*$", __import__("re").M)


def _check_answer(rep: dict) -> dict:
    """``ok`` and ``verdict`` for a check_only reply, by the rule ``kbox sass text-edit --check``
    exits by: refuse (the apply would refuse; exit 1), unavailable (the check could not run, or its
    walk was cut; exit 2) or ok (exit 0)."""
    from kerneltools.sassedit import edit_gate as _gate
    gate = rep.get("gate") or {}
    if gate.get("verdict") == "refuse" and gate.get("kind") != _gate.TRUNCATED_KIND:
        return {"ok": False, "stage": "check", "verdict": "refuse", "error": gate.get("fix")}
    if gate.get("verdict") == "refuse" or not rep.get("ok") or gate.get("verdict") == "unavailable":
        return {"ok": False, "stage": "check", "verdict": "unavailable",
                "error": rep.get("error") or gate.get("error") or gate.get("fix")}
    return {"ok": True, "verdict": "ok"}


def capabilities() -> dict[str, bool]:
    """Which remote tools work on this host, probed with the resolvers execution uses: lookup always;
    analyze needs nvdisasm; reschedule also cuda-edit, the sass_sched bundle and the assembler; resize
    the whole edit toolchain and cuobjdump; a flagless insert the bundle."""
    from kerneltools.sassedit import edit_cli as _edit_cli, sched as _sched, tools as _tools
    try:
        nvdisasm = _edit_cli.nvdisasm_bin() is not None
    except Exception:
        nvdisasm = False
    try:
        asm = bool(_cubin.assembler_available())
    except Exception:
        asm = False
    try:
        cuda_edit = _tools.locate_cuda_edit().exists()  # $CUDA_EDIT may name a missing file
    except (Exception, SystemExit):  # the locators raise SystemExit when absent
        cuda_edit = False
    try:
        cuobjdump = bool(_tools.locate_cuobjdump())  # a resize's dump reads -elf
    except (Exception, SystemExit):
        cuobjdump = False
    try:
        _tools.locate_nv_root(require_freeform=True)  # the workflow's own resolver
        workflow = True
    except (Exception, SystemExit):
        workflow = False
    try:
        sched = workflow and cuda_edit and _sched.sched_unavailable_reason() is None
    except (Exception, SystemExit):
        sched = False
    return {"sass_lookup": True, "sass_analyze": nvdisasm,
            "sass_reschedule": nvdisasm and cuda_edit and sched,
            "sass_reschedule_rename": nvdisasm and cuda_edit and sched and asm,
            "sass_resize": nvdisasm and asm and cuda_edit and workflow and cuobjdump,
            "sass_resize_sched": (nvdisasm and asm and cuda_edit and workflow
                                  and cuobjdump and sched),
            "sass_textedit": (nvdisasm and asm and cuda_edit and workflow
                              and cuobjdump and sched)}
