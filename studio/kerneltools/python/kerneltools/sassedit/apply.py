"""Applying a project: cuda-edit apply, redump byte-verify, the oracle gate,
deferred verification and `apply-project`."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import contextvars
from enum import Enum, auto
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath

from kerneltools.sassedit import attrs as _attrs
from kerneltools.sassedit import changes as _changes
from kerneltools.sassedit import common as _common
from kerneltools.sassedit import cubins as _cubins
from kerneltools.sassedit import gate_prewarm as _gate_prewarm
from kerneltools.sassedit import jsonl as _jsonl
from kerneltools.sassedit import plan as _plan
from kerneltools.sassedit import project as _project
from kerneltools.sassedit import provenance as _provenance
from kerneltools.sassedit import redump as _redump
from kerneltools.sassedit import sched as _sched
from kerneltools.sassedit import session as _session
from kerneltools.sassedit import status as _status
from kerneltools.sassedit import tools as _tools
from kerneltools.sassedit import verdict as _verdict
from kerneltools.sassedit import workspace as _workspace
from kerneltools.sassedit.apply_gates import (
    discard_applied_output, embedded_cubins, encoding_gate, hidden_desc_gate,
    jtcopy_reports, jump_table_gate, nvinfo_baseline, nvinfo_table_gate,
    register_budget, reuse_gate, suspended_edit_gate,
)
from rsi_core.idwalk import Unusable as _Unusable
from rsi_core.io import atomic_path, note_written


def cmd_apply(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    try:
        _project._run_session_preflight(args, dump_dir)
        _changes._run_dump_preflight(args, dump_dir)
        _changes._run_change_expectation_preflight(args, dump_dir)
        rc = _write_output(dump_dir, args.out, force=bool(args.force), set_regcount=None,
                           redump_dir=None, timer=_common._PhaseTimer(False))
        if not rc:
            _record_output(args.out, dump_dir)
        return rc
    except (OSError, ValueError) as exc:
        _session.note_error(exc)
        _session.emit(f"error: {exc}", file=sys.stderr)
        return 1


def _verify_redump_bytes(actual_path: Path, shown: str, expected_path: Path, expected: bytes, kind: str) -> None:
    if not actual_path.is_file():
        raise ValueError(f"{actual_path}: redumped {kind} payload is missing")
    actual = actual_path.read_bytes()
    expected_sha = _tools._sha256_bytes(expected)
    actual_sha = _tools._sha256_bytes(actual)
    if actual != expected:
        raise ValueError(
            f"{actual_path}: redumped {kind} mismatch for {shown}: expected bytes from "
            f"{expected_path} ({len(expected)} bytes, sha256 {expected_sha}), "
            f"got {len(actual)} bytes, sha256 {actual_sha}"
        )
    _session.emit(
        f"verified redumped {kind} {shown} matches {expected_path} "
        f"({len(actual)} bytes, sha256 {actual_sha})"
    )


def _verify_redump_cubin_expectations(redump_dir: Path, expectations: list[tuple[str, Path, bytes]]) -> None:
    for cubin_dir, expected_path, expected in expectations:
        _cubins._find_manifest_cubin(redump_dir, cubin_dir)
        _verify_redump_bytes(
            redump_dir / cubin_dir / "cubin.cubin", cubin_dir,
            expected_path, expected, "cubin")


def _redump_kernel_path(redump_dir: Path, cubin_dir: str | None, kernel_name: str) -> tuple[str, Path]:
    manifest = _project._load_dump_manifest(redump_dir)
    matches: list[tuple[str, Path]] = []
    for cubin in manifest.get("cubins", []):
        current_dir = cubin["dir"]
        if cubin_dir is not None and current_dir != cubin_dir:
            continue
        for kernel in cubin.get("kernels", []):
            if kernel.get("name") == kernel_name:
                matches.append((current_dir, redump_dir / current_dir / kernel["bin"]))
    if not matches:
        scope = f" in {cubin_dir}" if cubin_dir else ""
        raise ValueError(f"{redump_dir}: no redumped kernel {kernel_name!r}{scope}")
    if len(matches) != 1:
        options = ", ".join(f"{current_dir}:{kernel_name}" for current_dir, _path in matches)
        raise ValueError(
            f"{redump_dir}: redumped kernel {kernel_name!r} is ambiguous; "
            f"use CUBIN_DIR:KERNEL in --expect-redump-kernel ({options})"
        )
    return matches[0]


def _verify_redump_kernel_expectations(
    redump_dir: Path,
    expectations: list[tuple[str | None, str, Path, bytes]],
) -> None:
    for cubin_dir, kernel_name, expected_path, expected in expectations:
        actual_cubin_dir, actual_path = _redump_kernel_path(redump_dir, cubin_dir, kernel_name)
        _verify_redump_bytes(
            actual_path, f"{actual_cubin_dir}:{kernel_name}",
            expected_path, expected, "kernel")


# apply-project --line-map: the cuda-edit/line-map@1 build and rewrite (INLINE_SASS_CONTRACT.md §13)

def _line_map_rows(origins: list[str], attrs: list[str]) -> tuple[list[dict[str, object]], int]:
    """cuda-edit/line-map@1 rows from workspace provenance: a kept row maps its old_pc, an origin=new row
    its SRC= tag, which needs line and file. Any untagged row means the caller skips the whole map."""
    rows: list[dict[str, object]] = []
    untagged = 0
    for i, (origin, attr_text) in enumerate(zip(origins, attrs)):
        row: dict[str, object] = {"new_addr": i * 16, "old_addr": None, "file": None, "line": None}
        if origin == "new":
            src = _attrs._attrs_src(attr_text)
            source_origin = _attrs._attrs_src_origin(attr_text)
            if source_origin is not None:
                row["old_addr"] = source_origin
            elif src is None or src[1] is None:
                untagged += 1
            else:
                row["line"], row["file"] = src[0], src[1]
        else:
            row["old_addr"] = int(origin, 0)
        rows.append(row)
    return rows, untagged


def _line_map_path(out: str, cubin_dir: str, kernel: str) -> Path:
    """``<out>.linemap.<cubin_dir>.<kernel>.json``, sanitized and capped (a mangled name can pass the
    file-name limit)."""
    tag = f"{cubin_dir}.{kernel}"
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", tag)
    if len(safe) > 100:
        safe = f"{safe[:64]}.{_tools._sha256_bytes(tag.encode())[:16]}"
    return Path(f"{out}.linemap.{safe}.json")


def _build_project_line_maps(
    dump_dir: Path, change_report: dict[str, object], out: str,
) -> tuple[list[tuple[str, str, Path]], list[str]]:
    """One line-map JSON per changed kernel beside the output: ``(maps, notes)``, notes naming each
    skipped kernel. Untouched kernels get no map: their line tables stay byte-identical."""
    rows = change_report.get("rows")
    changed = [row for row in (rows if isinstance(rows, list) else [])
               if isinstance(row, dict) and row.get("kind") == "kernel"]
    if not changed:
        return [], []
    workspace = _workspace._load_workspace_manifest(dump_dir)
    sass_by_key: dict[tuple[str, str], Path] = {}
    for row in workspace.get("kernels", []):
        if isinstance(row, dict):
            sass_by_key[(str(row.get("cubin_dir")), str(row.get("kernel")))] = (
                dump_dir.joinpath(*PurePosixPath(str(row["sass"])).parts))
    maps: list[tuple[str, str, Path]] = []
    notes: list[str] = []
    for row in changed:
        cubin_dir = str(row["cubin_dir"])
        kernel = str(row["kernel"])
        sass_path = sass_by_key.get((cubin_dir, kernel))
        if sass_path is None or not sass_path.is_file():
            raise ValueError(
                f"{dump_dir}: --line-map found no workspace jsonl for changed kernel "
                f"{cubin_dir}:{kernel}; the line map needs the workspace provenance — "
                "re-dump the bundle"
            )
        _t, _labels, _lines, _meta, instructions = _jsonl._read_qrc_jsonl(sass_path)
        origins: list[str] = []
        attrs: list[str] = []
        for idx, item in enumerate(instructions):
            origins.append(_jsonl._normalize_jsonl_old_pc(item.get("old_pc", _jsonl._JSONL_MISSING), sass_path, idx + 1))
            attrs.append(_jsonl._normalize_jsonl_attrs(item.get("attrs", ""), sass_path, idx + 1))
        map_rows, untagged = _line_map_rows(origins, attrs)
        if untagged:
            notes.append(f"line map skipped: {untagged} untagged new row(s) in {cubin_dir}:{kernel}")
            continue
        doc = {
            "schema": "cuda-edit/line-map@1", "kernel": kernel, "text_len": len(map_rows) * 16,
            "rows": map_rows,
        }
        map_path = _line_map_path(out, cubin_dir, kernel)
        map_path.write_text(json.dumps(doc, indent=1) + "\n")
        maps.append((cubin_dir, kernel, map_path))
    return maps, notes


def _all_workspace_kernel_expectations(
    dump_dir: Path,
    change_report: dict[str, object],
) -> list[tuple[str | None, str, Path, bytes]]:
    """Every workspace kernel's dump bin as a redump expectation: under --line-map the DWARF rewrite must
    leave every kernel's .text unchanged, untouched ones included (kernels share prologue bytes, so a
    stray write lands anywhere). Kernels of whole-cubin-replaced dirs are left out."""
    replaced = {str(item) for item in change_report.get("changed_cubins", [])}
    workspace = _workspace._load_workspace_manifest(dump_dir)
    out: list[tuple[str | None, str, Path, bytes]] = []
    for row in workspace.get("kernels", []):
        if not isinstance(row, dict):
            continue
        cubin_dir = str(row["cubin_dir"])
        if cubin_dir in replaced:
            continue
        bin_path = dump_dir.joinpath(*PurePosixPath(str(row["bin"])).parts)
        out.append((cubin_dir, str(row["kernel"]), bin_path, bin_path.read_bytes()))
    return out


def _cuda_edit_supports_line_map(cuda_edit: Path) -> bool:
    """Whether cuda-edit lists line-map: an older binary gets a named note and stale tables, never a
    crash mid-apply."""
    try:
        proc = subprocess.run([str(cuda_edit)], check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "line-map" in f"{proc.stdout}\n{proc.stderr}"


class _LineMapRefused(Exception):
    """cuda-edit refused one kernel's line map, so its temp output is not published."""


def _rewrite_line_tables(out: str, line_maps: list[tuple[str, str, Path]]) -> None:
    """``cuda-edit line-map`` per map, in place, after ``cuda-edit apply`` and before the oracle gate and
    the re-dump: the gate judges the final bytes and the widened redump byte-verify proves the rewrite
    touched no .text byte. A cuda-edit refusal keeps that kernel's bytes with a named note; a timeout
    is fatal (kind ``line_map``, output removed)."""
    cuda_edit = _tools.locate_cuda_edit()
    t0 = time.perf_counter()
    rewrote = 0
    fact = _line_map_fact()
    for cubin_dir, kernel, map_path in line_maps:
        try:
            # cuda-edit writes the temp; a refusal or a timeout removes it and publishes nothing
            with atomic_path(out, fsync=False) as tmp:
                try:
                    proc = subprocess.run(
                        [str(cuda_edit), "line-map", out, tmp, "--map", str(map_path)],
                        check=False, capture_output=True, text=True,
                        timeout=_common.CUDA_EDIT_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    # a hang is no per-kernel refusal: the caller cannot tell stale tables from
                    # rewritten ones, so fail closed
                    try:
                        os.unlink(out)
                    except OSError:
                        pass
                    raise _common.refusal(
                        "line_map",
                        f"cuda-edit line-map for {cubin_dir}:{kernel} ran longer than "
                        f"{_common.CUDA_EDIT_TIMEOUT_S} s; refusing the apply (removed {out})")
                if proc.returncode:
                    raise _LineMapRefused
        except _LineMapRefused:
            why = (proc.stderr or proc.stdout).strip().splitlines()
            refused = (
                f"line map: rewrite refused for {cubin_dir}:{kernel}: "
                f"{why[0] if why else f'cuda-edit exited {proc.returncode}'} "
                "(line tables left stale)"
            )
            fact["refused"].append(refused)
            _session.emit(refused)
            continue
        for stream in (proc.stdout, proc.stderr):
            text = stream.strip()
            if text:
                # cuda-edit's own per-kernel outcome lines, read here by the tool's owner so no caller
                # reads narration
                fact["markers_dropped"].extend(
                    ln.strip() for ln in text.splitlines() if "inline-markers=dropped" in ln)
                _session.emit(text)
        rewrote += 1
    if rewrote:
        ms = (time.perf_counter() - t0) * 1e3
        fact["rewritten"] = rewrote
        fact["ms"] = round(ms, 1)
        _session.emit(
            f"line map: rewrote line tables for {rewrote} kernel(s) "
            f"via cuda-edit line-map ({ms:.0f} ms)"
        )


def _line_map_fact() -> dict:
    """The current call's line-map result (session fact ``line_map``): {"skipped", "refused",
    "markers_dropped", "rewritten", "ms", "unsupported"}."""
    rec = _session._RECORD.get()
    fresh = {"skipped": [], "refused": [], "markers_dropped": [], "rewritten": 0, "unsupported": False}
    if rec is None:
        return fresh
    return rec.facts.setdefault("line_map", fresh)


def _parse_regcount_specs(specs) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for spec in specs or []:
        kernel, sep, value = str(spec).rpartition("=")
        if not sep or not kernel:
            raise ValueError(f"--set-regcount wants KERNEL=N, got {spec!r}")
        try:
            n = int(value)
        except ValueError:
            raise ValueError(f"--set-regcount wants an integer count, got {spec!r}")
        if not 1 <= n <= 255:
            raise ValueError(f"--set-regcount count must be 1..255, got {spec!r}")
        out.append((kernel, n))
    return out


def _image_reader():
    """Reuse an extraction across a rename, never across a change of host bytes."""
    last = None

    def read(path, data):
        nonlocal last
        held = last
        if held is not None and held[0] == data:
            return held[1]
        images = embedded_cubins(path, data)
        last = data, images
        return images

    return read


class _Output(Enum):
    """Who owns the output if verification refuses it."""

    FRESH = auto()        # The oracle can discard the new file.
    REPLACEMENT = auto()  # The writer restores the previous file.
    DEFERRED = auto()     # verify-applied only reports on a file the caller owns.


def _write_output(dump_dir, out, *, force: bool, set_regcount, redump_dir, timer,
                  reuse_planned=frozenset(), prewarm=False, cancel=None, read_images=None, verify=None) -> int:
    """Run one writer and judge its output for all three apply commands.

    The oracle prewarm predicts the bytes in a private copy. It can skip checks that
    leave them alone. Only the real apply records a result, and only after a write.
    """
    specs = _parse_regcount_specs(set_regcount)
    read_images = read_images or _image_reader()
    bases = nvinfo_baseline(dump_dir, force=force)  # the destination may be the input
    # A gate may discard the candidate, even without an explicit count. Keep an
    # existing file (possibly the input) untouched until the candidate has passed.
    existing = os.path.lexists(out)
    dest = Path(out).resolve() if existing else Path(out)
    stage = (tempfile.TemporaryDirectory(dir=dest.parent, prefix=".kbox-apply-")
             if specs or existing else nullcontext())
    with stage as tmp:
        target = os.path.join(tmp, "intermediate.cubin") if tmp else out
        cmd = [str(_tools.locate_cuda_edit()), "apply", str(dump_dir), str(target)]
        if force:
            cmd.append("--force")
        with timer.phase("cuda-edit.apply"):
            proc = _common.run_tool(cmd, what="cuda-edit apply", cancel=cancel)
        if proc.returncode:
            if proc.stdout:
                _session.emit(proc.stdout.replace(str(target), str(out)), end="", flush=True)
            if not prewarm:
                _raise_ki327(proc)
                _session.note_error(ValueError(f"cuda-edit apply exited {proc.returncode}"))
            return proc.returncode
        if specs:
            with timer.phase("set-regcount"):
                from kerneltools.sassedit.reschedule import set_regcount_bytes
                data = Path(target).read_bytes()
                for kernel, value in specs:
                    try:
                        data = set_regcount_bytes(data, value, kernel=kernel)
                    except ValueError as exc:
                        raise ValueError(f"--set-regcount {kernel}={value}: {exc}") from None
                Path(target).write_bytes(data)
        if not prewarm:
            with timer.phase("suspended-edit-gate"):
                suspended_edit_gate(target, dump_dir, redump_dir=redump_dir, force=force, read_images=read_images)
            with timer.phase("encoding-gate"):
                encoding_gate(target, redump_dir=redump_dir, read_images=read_images)
            with timer.phase("reuse-gate"):
                reuse_gate(target, dump_dir, redump_dir=redump_dir, planned=reuse_planned, read_images=read_images)
            with timer.phase("jump-table-gate"):
                jump_table_gate(target, dump_dir, redump_dir=redump_dir, read_images=read_images,
                                reports=jtcopy_reports(proc, target, redump_dir))
        # A kernel naming a register past its allocation may need a larger count.
        with timer.phase("register-budget"):
            register_budget(target, dump_dir, redump_dir=redump_dir, bases=bases, read_images=read_images,
                            cuda_edit=cmd[0])
        with timer.phase("hidden-desc-gate"):
            hidden_desc_gate(target, dump_dir, redump_dir=redump_dir)
        with timer.phase("nvinfo-table-gate"):
            nvinfo_table_gate(target, dump_dir, redump_dir=redump_dir, bases=bases, read_images=read_images)

        # Only an existing output name needs rollback. This includes a link
        # with no target yet. A count stamp alone also uses a temporary file.
        if existing:
            rc = _replace_output(Path(target), dest, redump_dir, verify)
        else:
            if tmp:
                _install_for_check(target, dest)
            elif proc.stdout:
                _session.emit(proc.stdout, end="")
            # On an expectation mismatch the fresh output and redump explain the difference.
            rc = verify(_Output.FRESH) if verify else 0
        if rc or not tmp:
            return rc
        note_written(out)
        if proc.stdout:
            shown = "the intermediate cubin" if specs else str(out)
            _session.emit(proc.stdout.replace(target, shown), end="")
        if specs:
            _session.emit(f"wrote {out} after checking the register counts")
        return 0


def _install_for_check(source, dest):
    """Install a rebuildable cubin or restore its predecessor. Only the accepted result
    earns the caller's note_written, once, under the name the caller chose."""
    os.replace(source, dest)


def _replace_output(candidate, dest, redump_dir, verify):
    """The redump must name the final path. Keep the old inode until it passes."""
    existed = dest.exists()
    if existed and not os.access(dest, os.W_OK):
        raise PermissionError(f"cannot write {dest}")
    linked = existed and dest.stat().st_nlink > 1
    if not verify:
        if linked:
            shutil.copy(candidate, dest)
        else:
            _install_for_check(candidate, dest)
        return 0
    previous = candidate.with_name("previous")
    if existed:
        previous.hardlink_to(dest)
    _install_for_check(candidate, dest)
    rc = 1
    try:
        rc = verify(_Output.REPLACEMENT)
        if not rc and linked:
            # cuda-edit writes through links. Update the other names only after verification.
            shutil.copy(dest, previous)
        return rc
    finally:
        if linked or (rc and existed):
            _install_for_check(previous, dest)
        if rc:
            if existed:
                _session.emit(f"restored the previous output at {dest}", file=sys.stderr)
            else:
                dest.unlink(missing_ok=True)
            shutil.rmtree(redump_dir, ignore_errors=True)


def _apply_redump_checked(
    args: argparse.Namespace, dump_dir: Path, cubin_expectations: list[tuple[str, Path, bytes]],
    kernel_expectations: list[tuple[str | None, str, Path, bytes]], *,
    timer: _common._PhaseTimer | None = None, line_maps: list[tuple[str, str, Path]] | None = None,
    assemble_report: dict | None = None,
) -> int:
    """Apply and re-dump a workspace. The project's plan already checked reuse for
    the kernels it assembled. The reuse gate checks the rest."""
    timer = timer or _common._PhaseTimer(False)
    redump_dir = Path(args.redump_dir)
    if redump_dir.exists():
        raise ValueError(f"{redump_dir}: redump destination already exists")

    planned = frozenset(map(str, assemble_report.get("changed_kernels") or ())) if assemble_report else frozenset()
    read_images = _image_reader()

    def verify(mode: _Output):
        # --line-map: rewrite the DWARF line tables after apply, before the gate and the re-dump
        if line_maps:
            if _cuda_edit_supports_line_map(_tools.locate_cuda_edit()):
                with timer.phase("cuda-edit.line-map"):
                    _rewrite_line_tables(args.out, line_maps)
            else:
                _line_map_fact()["unsupported"] = True
                _session.emit(
                    f"line map: cuda-edit has no line-map subcommand; "
                    f"{len(line_maps)} map file(s) written, line tables NOT rewritten "
                    "(rebuild cudaparsers/cuda-edit to enable the rewrite)"
                )
        # --defer-verify: the bytes are final here. Stage everything the verification needs, expectation
        # bytes included (a later re-stamp may move the dump bins), and return without the gate and the
        # re-dump; the output is unverified until `verify-applied` runs the same checks.
        if getattr(args, "defer_verify", False):
            with timer.phase("defer-verify-stage"):
                _stage_deferred_verify(dump_dir, args, cubin_expectations, kernel_expectations)
            _session.emit(
                f"deferred verify: staged {len(cubin_expectations)} cubin / "
                f"{len(kernel_expectations)} kernel expectation(s) for {args.out} "
                f"— run `verify-applied {dump_dir} <redump_dir>` before trusting "
                "the bytes"
            )
            rc = 0
        else:
            rc, data = _verify_applied_output(
                args, redump_dir, cubin_expectations, kernel_expectations, timer=timer,
                oracle=bool(getattr(args, "oracle_gate", False)), mode=mode, read_images=read_images)
            if rc == 0 and getattr(args, "oracle_gate", False) and _redump_holds(redump_dir, data):
                args._judged_bytes = data
        # An unsuccessful redump can leave a new, unverified file. Record its
        # provenance only if the caller is keeping it.
        if rc and mode is _Output.REPLACEMENT:
            return rc
        with timer.phase("verdict"):
            rows = list(assemble_report.get("rows") or ()) if not rc and assemble_report is not None else None
            _record_output(args.out, dump_dir, args=args, rows=rows)
        return rc

    return _write_output(dump_dir, args.out, force=bool(args.force),
                         set_regcount=getattr(args, "set_regcount", None), redump_dir=redump_dir,
                         timer=timer, reuse_planned=planned, read_images=read_images, verify=verify)


def _raise_ki327(proc) -> None:
    """cuda-edit's suspended-arch refusal (cudaparsers src/suspended.rs, the line tagged KI-327) as a ``sched`` refusal, its line first."""
    text = "%s\n%s" % (getattr(proc, "stdout", "") or "", getattr(proc, "stderr", "") or "")
    for line in text.splitlines():
        if "KI-327" in line:
            msg = line.strip()
            msg = msg[len("error: "):] if msg.startswith("error: ") else msg
            raise _common.refusal("sched", "refused: " + msg)


def _redump_holds(redump_dir, data: bytes) -> bool:
    return _redump_mismatch(redump_dir, data) is None


def _redump_mismatch(redump_dir, data: bytes) -> str | None:
    """None when the redump holds exactly ``data`` as its one cubin, else why not, for the bytes' kept
    reason: a manifest or cubin that cannot be read again counts, since nothing then ties the gate's
    bytes to the redump's."""
    try:
        m = json.loads((Path(redump_dir) / "manifest.json").read_text())
        cubins = m.get("cubins") or []
        if len(cubins) != 1:
            return "the redump holds %d cubins, not one" % len(cubins)
        if (Path(redump_dir) / cubins[0]["dir"] / "cubin.cubin").read_bytes() != bytes(data):
            return "the redump's cubin is not the bytes the oracle gate judged"
    except (OSError, ValueError, KeyError, TypeError) as e:
        return "the redump could not be read again (%s: %s)" % (type(e).__name__, e)
    return None


def _print_gate_verdict(sha256: str, ms: float) -> None:
    """The machine-readable oracle-gate verdict line (``oracle-gate@1`` + JSON of accepts, sha256, ms):
    anchored, with no caller-controlled string in it, unlike the prose line that prints the path.
    Callers also compare ``sha256`` with the bytes they hold."""
    verdict = {"accepts": True, "sha256": sha256, "ms": round(ms, 1)}
    _session.note("gate", verdict)
    _session.emit("oracle-gate@1 " + json.dumps(verdict, sort_keys=True))


def _redump_and_verify(
    args: argparse.Namespace, redump_dir: Path, cubin_expectations: list[tuple[str, Path, bytes]],
    kernel_expectations: list[tuple[str | None, str, Path, bytes]], *, timer: _common._PhaseTimer,
) -> int:
    with timer.phase("cuda-edit.redump"):
        redump_code, redump_output = _project._cuda_edit_dump_raw(Path(args.out), Path(args.redump_dir))
    if redump_output:
        _session.emit(redump_output, end="" if redump_output.endswith("\n") else "\n")
    if redump_code:
        _session.note_error(ValueError(f"cuda-edit redump exited {redump_code}"))
        return redump_code
    with timer.phase("redump-lock"):
        _provenance._write_workflow_lock(args.out, redump_dir)
    with timer.phase("redump-guide"):
        _workspace._write_project_guide(redump_dir)
    with timer.phase("redump-manifest-check"):
        _project._verify_manifest_expectations(redump_dir, args)
    with timer.phase("redump-byte-verify"):
        _verify_redump_cubin_expectations(redump_dir, cubin_expectations)
        _verify_redump_kernel_expectations(redump_dir, kernel_expectations)
    return 0


def _verify_applied_output(args, redump_dir, cubin_expectations, kernel_expectations,
                           *, timer, oracle: bool, mode: _Output, read_images=None) -> tuple[int, bytes]:
    """Verify one held output through the oracle and an independent redump, for immediate and deferred
    apply alike: the oracle sees a private copy, every verdict names those bytes, redump failures keep
    their precedence, and the oracle thread is joined even when a redump check raises. A redump that
    could not run (an OSError) judged nothing, so an oracle that rejects the bytes decides over it,
    and its error stands only when the oracle rejects nothing. Only verify-applied reports a gate
    that could not run as ``unchecked``. An immediate apply can still restore a previous output."""
    data = Path(args.out).read_bytes()
    gate_box = {"steps": {}}
    gate_thread = None
    if oracle:
        from kerneltools.sassedit.edit_cli import GateNotRun, gate_steps, oracle_gate_bytes
        from kerneltools.sassedit.jumptables import is_cubin
        from rsi_core import nvdisasm as _nvd
        # nvdisasm's slot line is per thread: the gate keeps the request's (a person waiting takes the
        # reserved slot first), which a new thread would otherwise read from NVDISASM_PRIORITY
        line = _nvd.is_interactive()

        def check_output():
            if is_cubin(data):
                return oracle_gate_bytes(data)
            images = (read_images or embedded_cubins)(args.out, data)
            if not images:
                return GateNotRun("the output holds no CUDA cubin for nvdisasm to check")
            for idx, image in images.items():
                bad = oracle_gate_bytes(image)
                if bad:
                    why = f"cubin{idx}: {bad}"
                    return GateNotRun(why) if isinstance(bad, GateNotRun) else why
            gate_box["images"] = len(images)
            return None

        def run_gate():
            started = time.perf_counter()
            try:
                with _nvd.interactive(line), gate_steps(gate_box["steps"]):
                    gate_box["bad"] = check_output()
            except Exception as exc:
                gate_box["bad"] = GateNotRun(f"oracle gate failed to run: {exc}")
            gate_box["ms"] = (time.perf_counter() - started) * 1e3
            gate_box["steps"].update(_nvd.thread_ms())

        gate_thread = threading.Thread(
            target=contextvars.copy_context().run, args=(run_gate,),
            name="verify-applied-oracle-gate" if mode is _Output.DEFERRED else "apply-oracle-gate")
        gate_thread.start()
    # the bytes are final: the caller's own passes over them start now, beside the gate and the redump
    _gate_prewarm.run_beside(args.out)
    broke = None
    try:
        rc = _redump_and_verify(args, redump_dir, cubin_expectations, kernel_expectations, timer=timer)
        if gate_thread is not None and rc == 0:
            # the caller's work that needs the re-dump, while the gate's pass still runs. What it raises past
            # run_while_gate is raised below, after the gate's verdict. An oracle refusal wins over an
            # Exception or a SystemExit (a door failure in the diff). Any other BaseException, an interrupt or
            # an engine's own self-check (sass_sched's KeptAnswerDiffers, BaseExceptions so that no handler
            # makes them quiet), is raised with the refusal as its cause, once the refusal removed its files.
            try:
                with timer.phase("while-gate"):
                    _gate_prewarm.run_while_gate()
            except BaseException as exc:  # noqa: BLE001 - raised below
                broke = exc
    except OSError as exc:
        broke, rc = exc, 1                # raised below, unless the oracle rejects the bytes
    finally:
        if gate_thread is not None:
            with timer.phase("oracle-gate-join"):
                gate_thread.join()
            _gate_rows(timer, gate_box)
    if oracle:
        bad = gate_box.get("bad", GateNotRun("oracle gate returned no verdict"))
        if bad:
            if mode is _Output.FRESH:
                discard_applied_output(args.out, redump_dir)
                subject = f"(removed {args.out} and {redump_dir})"
            else:
                subject = f"of {args.out}"
            if isinstance(bad, GateNotRun):
                # a redump that exited judged the bytes; one a signal killed (rc < 0) judged
                # nothing, like the gate, so it stays unjudged and records no failure of the bytes
                if rc > 0 and broke is None:
                    refused = _common.refusal(
                        "redump",
                        f"cuda-edit redump exited {rc} {subject} (and the oracle gate could not judge "
                        f"the applied encoding:\n{bad})",
                    )
                else:
                    kind = "unchecked" if mode is _Output.DEFERRED else "oracle"
                    refused = _common.refusal(
                        kind, f"the oracle gate could not judge the applied encoding {subject}:\n{bad}")
            else:
                refused = _common.refusal("oracle", f"nvdisasm rejects the applied encoding {subject}:\n{bad}")
            if broke is not None and not isinstance(broke, (Exception, SystemExit)):
                raise broke from refused
            raise refused
    if broke is not None:
        raise broke
    if oracle and rc == 0:
        sha = _tools._sha256_bytes(data)
        ms = float(gate_box["ms"])
        checked = f"the CUDA images in {args.out}" if gate_box.get("images") else args.out
        _session.emit(f"oracle gate: nvdisasm accepts {checked} (sha256 {sha}, {ms:.0f} ms)")
        _print_gate_verdict(sha, ms)
    return rc, data


def _gate_rows(timer: _common._PhaseTimer, gate_box: dict) -> None:
    """The gate thread's own rows, added once it has joined: ``oracle-gate`` (its whole time), then
    ``oracle-gate.<step>`` for each step oracle_gate took (edit_cli.gate_steps) and for the door's slot
    waits, nvdisasm runs and store reads and writes on that thread (rsi_core.nvdisasm.thread_ms). The
    gate overlaps the re-dump and the while-gate work, so these say what a long oracle-gate-join waited
    for. The door's rows are parts of the step rows (listing, own-pass), so a sum of every
    oracle-gate.* row counts them twice."""
    if "ms" in gate_box:
        timer.add("oracle-gate", gate_box["ms"] / 1e3)
    for name, ms in gate_box["steps"].items():
        timer.add("oracle-gate." + name, ms / 1e3)


DEFERRED_VERIFY_NAME = "qrc_deferred_verify.json"
_DEFERRED_VERIFY_BLOB_DIR = "deferred_verify_expect"
_DEFERRED_VERIFY_FORMAT = "qrc-deferred-verify-v1"


def _stage_deferred_verify(
    dump_dir: Path, args: argparse.Namespace, cubin_expectations: list[tuple[str, Path, bytes]],
    kernel_expectations: list[tuple[str | None, str, Path, bytes]],
) -> None:
    """Persist the redump byte-verify plan for `verify-applied`, expectation bytes copied: later edits
    may rewrite the dump bins."""
    blob_dir = dump_dir / _DEFERRED_VERIFY_BLOB_DIR
    shutil.rmtree(blob_dir, ignore_errors=True)
    blob_dir.mkdir()
    doc: dict[str, object] = {
        "format": _DEFERRED_VERIFY_FORMAT, "out": str(Path(args.out).resolve()),
        "force": bool(getattr(args, "force", False)), "cubin": [], "kernel": [],
    }
    for i, (cubin_dir, _path, expected) in enumerate(cubin_expectations):
        name = f"cubin{i}.bin"
        (blob_dir / name).write_bytes(expected)
        doc["cubin"].append({"cubin_dir": cubin_dir, "blob": name})
    for i, (cubin_dir, kernel, _path, expected) in enumerate(kernel_expectations):
        name = f"kernel{i}.bin"
        (blob_dir / name).write_bytes(expected)
        doc["kernel"].append({"cubin_dir": cubin_dir, "kernel": kernel, "blob": name})
    (dump_dir / DEFERRED_VERIFY_NAME).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")


def cmd_verify_applied(args: argparse.Namespace) -> int:
    """Run the verification a `--defer-verify` apply staged: the inline re-dump, byte-verify and
    bytes-bound oracle gate, on the recorded output. Nonzero on any failed check; the output is not
    deleted (the caller owns invalidation)."""
    dump_dir = Path(args.dir)
    timer = _common._timer_from_args(args)
    try:
        doc_path = dump_dir / DEFERRED_VERIFY_NAME
        if not doc_path.is_file():
            raise ValueError(
                f"{doc_path}: no staged deferred verification — run "
                "`apply-project --defer-verify` first")
        doc = json.loads(doc_path.read_text())
        if not isinstance(doc, dict) or doc.get("format") != _DEFERRED_VERIFY_FORMAT:
            raise ValueError(
                f"{doc_path}: unsupported deferred-verify format "
                f"{doc.get('format') if isinstance(doc, dict) else doc!r}")
        out = str(doc["out"])
        if not Path(out).is_file():
            raise ValueError(f"{out}: the applied output to verify is missing")
        blob_dir = dump_dir / _DEFERRED_VERIFY_BLOB_DIR
        cubin_expectations = []
        for e in doc.get("cubin", []):
            p = blob_dir / str(e["blob"])
            cubin_expectations.append((str(e["cubin_dir"]), p, p.read_bytes()))
        kernel_expectations = []
        for e in doc.get("kernel", []):
            p = blob_dir / str(e["blob"])
            kernel_expectations.append((e.get("cubin_dir"), str(e["kernel"]), p, p.read_bytes()))
        redump_dir = Path(args.redump_dir)
        if redump_dir.exists():
            raise ValueError(f"{redump_dir}: redump destination already exists")

        ns = argparse.Namespace(out=out, redump_dir=str(redump_dir), force=bool(doc.get("force", False)))
        rc, data = _verify_applied_output(
            ns, redump_dir, cubin_expectations, kernel_expectations, timer=timer,
            oracle=True, mode=_Output.DEFERRED)
        if rc:
            return rc
        if doc.get("verdict") and not doc.get("force"):
            state, why = _verdict_after_checks(doc["verdict"], redump_dir, data)
            _session.note("verdict", {"state": state, "unverified_why": why})
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        if isinstance(exc, OSError):
            # the check broke on a file it reads or writes (a full disk): it judged nothing
            exc = _common.refusal("unchecked", f"verify-applied could not run: {exc}")
        _session.note_error(exc)
        _session.emit(f"error: {exc}", file=sys.stderr)
        return 1
    _common._print_timings(args, timer)
    return 0


def cmd_apply_redump(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    try:
        cubin_expectations = _redump.parse_cubin_expectations(args.expect_redump_cubin)
        kernel_expectations = _redump.parse_kernel_expectations(args.expect_redump_kernel)
        _project._run_session_preflight(args, dump_dir)
        _changes._run_dump_preflight(args, dump_dir)
        _changes._run_change_expectation_preflight(args, dump_dir)
        return _apply_redump_checked(args, dump_dir, cubin_expectations, kernel_expectations)
    except (OSError, ValueError) as exc:
        _session.note_error(exc)
        _session.emit(f"error: {exc}", file=sys.stderr)
        return 1


def _record_output(out, dump_dir, rows=None, args=None) -> None:
    """Record this apply's output in the verdict store: its provenance (inputs, kinds,
    ``sched_below_contract``) and, from apply-project, the verified record when _why_not_verified finds
    nothing. A store that cannot be written fails soft: the output reads unverified. A request that
    keeps nothing uses a serve owner's temporary directory, when available, as service.verdict_of;
    it never writes to the shared store."""
    try:
        data = Path(out).read_bytes()
    except OSError:
        return
    keep = _verdict._can_record()
    below = False
    try:
        rec = _session._RECORD.get()
        bc = list((rec.facts.get("sched_below_contract") or []) if rec is not None else [])
        accepted = bool(rec is not None and rec.facts.get("sched_accepted"))
        inputs = [str(p) for p in sorted(Path(dump_dir).glob("*/cubin.cubin"))]
        inputs += [str(p) for p in sorted(Path(dump_dir).glob("*/*.bin"))]
        try:
            src = (_project._load_dump_manifest(Path(dump_dir)).get("input") or {}).get("path")
        except (OSError, ValueError):
            src = None
        if src:
            inputs.append(src)
        inputs += [r["current_sha256"] for r in rows or () if r.get("current_sha256")]
        if keep:
            _, input_below = _verdict._record_write(
                data, kinds=["accepted_pairs"] if accepted else [],
                tool="apply-project" if rows is not None else "apply",
                sched={"below_contract": bc}, inputs=inputs)
        judged = getattr(args, "_judged_bytes", None)
        if judged is not None and judged != data:
            data = judged  # the record is about the bytes the checks judged
            if keep:
                _, input_below = _verdict._record_write(data, tool="apply-project", inputs=inputs)
        if not keep:
            input_below = _verdict._inputs_below(data, inputs)
        below = bool(bc) or input_below
        arch = _output_arch(dump_dir)
        # every record the judgement reads is checked under one walk of the verifier's trees, and a
        # change landing meanwhile leaves the bytes unverified (identity.shared_walk). The record's own
        # re-check walks fresh and serves the store's read of the bytes after it, so that read costs no
        # walk, and the outer block's ``moved`` then says whether to read the store again.
        from kerneltools.sassedit import identity as _identity
        with _identity.shared_walk() as walk:
            with _identity.shared_walk() as inner:       # reads the outer block's walk
                why = _why_not_verified(data, dump_dir, rows, args, arch, bool(bc), accepted,
                                        input_below=input_below)
            if why is None and inner.moved:
                why = "a verifier input changed while the verdict was judged"
            if why is None and keep and getattr(args, "defer_verify", False):
                # no gate and no redump yet: verify-applied records it on exactly these bytes once both
                # pass
                doc_path = Path(dump_dir) / DEFERRED_VERIFY_NAME
                doc = json.loads(doc_path.read_text())
                # the identity the schedule was judged under: verify-applied records only under that
                # same one
                ident = _verdict.current_identity(arch, capture=True)
                if ident is None:
                    why = _verdict.NO_IDENTITY
                else:
                    doc["verdict"] = {"sha256": _verdict.sha256(data), "arch": arch, "identity": ident}
                    doc_path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
                    why = _verdict.PENDING_WHY  # the reply says: not finished
            if why is None and keep:
                _record_verified(data, arch)
            state = "below_contract" if not keep and input_below else _verdict.lookup(data)["state"]
        if state == "verified" and walk.moved:
            state = _verdict.lookup(data)["state"]       # outside the block: walked again, as before
    except (OSError, ValueError, _Unusable) as e:     # a libidwalk that cannot walk says its fix
        why, state = "verdict store: %s" % e, "unverified"
        if below or isinstance(e, _verdict._UnrecordedLowering):
            state = "below_contract"
        _session.emit("verdict store: %s not recorded (%s)" % (out, e), file=sys.stderr)
    if keep and why is not None and state != "verified":
        # a later lookup cannot know a deferred check still runs, so it gets DEFERRED_WHY
        _keep_why(data, _verdict.DEFERRED_WHY if why == _verdict.PENDING_WHY else why)
    _session.note("verdict", {"state": state, "unverified_why": why})


def _keep_why(data: bytes, why: str) -> None:
    """Keep ``why`` as the reason every later lookup of ``data`` gives (verdict.explain), when this request
    may keep anything; a store that cannot be written keeps nothing."""
    if not _verdict._can_record():
        return
    try:
        _verdict.record_why(data, why, _why_hint(why))
    except OSError:
        pass


def _output_arch(dump_dir) -> str:
    sms = [c.get("sm") for c in _project._load_dump_manifest(Path(dump_dir)).get("cubins") or ()]
    return _sched._sched_arch_for_sm(next((x for x in sms if x), None)) or "unknown"


def _record_verified(data: bytes, arch: str, expect_identity: dict | None = None) -> None:
    _verdict.record_verified(
        data, arch=arch, posture=_sched.VERIFIED_MODE, law_digest=_sched.law_digest(),
        expect_identity=expect_identity,
        verifier=_sched._ENGINE_PLAN + ".fill_partial",
        checked="the .text words of every kernel: each changed kernel filled by "
                "nvidia_mimicry from verified words, every other kernel verified words; "
                "NVIDIA's contract read clean (or none on this arch); the oracle gate "
                "and the redump byte-verify on these bytes; register counts only raised, never "
                "below a verified parent's")


def _verdict_after_checks(staged, redump_dir, data: bytes) -> tuple:
    """``(state, why)`` once verify-applied's checks passed: the staged record when the redump holds the bytes
    the gate judged (_settle_staged_verdict), else nothing recorded and why kept for the bytes."""
    miss = _redump_mismatch(redump_dir, data)
    if miss is None:
        return _settle_staged_verdict(staged, data)
    why = "verdict store: nothing recorded, because %s" % miss
    _keep_why(data, why)
    return "unverified", why


def _settle_staged_verdict(staged, data: bytes) -> tuple:
    """``(state, why)`` at verify-applied's end, once every check passed on ``data``: the staged verified record,
    else why it could not be written, kept for the bytes in place of the apply's "still running"
    (DEFERRED_WHY), so a later lookup, the page and an image's gallery bake say what happened."""
    try:
        why = _record_staged_verdict(staged, data)
        state = _verdict.lookup(data)["state"]
    except _Unusable as e:      # the checks passed; libidwalk cannot record or confirm the record
        _session.emit("verdict store: not recorded (%s)" % e, file=sys.stderr)
        state, why = "unverified", "verdict store: %s" % e
    if state == "verified":
        return state, None
    if why is not None:
        _keep_why(data, why)
    return state, why


def _record_staged_verdict(staged, data: bytes) -> str | None:
    """verify-applied's end: the verified record a --defer-verify apply staged, for exactly ``data``. None when
    it is recorded, else why not (no verifier identity now, or another one than the apply judged under), which
    the caller keeps for the bytes: the checks passed, so the apply's "still running" no longer says why."""
    if not isinstance(staged, dict) or staged.get("sha256") != _verdict.sha256(data) \
            or not isinstance(staged.get("identity"), dict):
        return "the deferred check's staged verdict names other bytes or no identity: nothing recorded"
    try:
        _record_verified(data, str(staged.get("arch")), expect_identity=staged["identity"])
    except (OSError, ValueError) as e:   # (a libidwalk that cannot walk: raised, for the caller to say)
        _session.emit("verdict store: not recorded (%s)" % e, file=sys.stderr)
        return "verdict store: %s" % e
    return None


def _why_not_verified(data, dump_dir, rows, args, arch, below, accepted=False, *,
                      input_below=False) -> str | None:
    if rows is None:
        return "the output was not built by apply-project"
    if accepted:
        return ("a check was relaxed: pairs accepted on the compiler's authority, not proven by the "
                "verifier (sched_accepted)")
    if below:
        return ("a below-contract fill (%s) is not guaranteed"
                % " or ".join(_sched.BELOW_CONTRACT_MODES))
    if input_below:
        return "the input reads below_contract and apply-project cannot verify words kept from a lowering"
    if getattr(args, "force", False):
        return "--force"
    if getattr(args, "sched_force_unproven", False):
        # a forced build may ship pairs the verifier could not prove, so it is never verified
        return "--sched-force-unproven"
    if _session.relaxations():
        return "a check was relaxed: " + ", ".join(_session.relaxations())
    why = unverified_why(data, rows, arch) or _regcount_why(data, dump_dir, args)
    if why:
        return why
    if not getattr(args, "defer_verify", False) and getattr(args, "_judged_bytes", None) != bytes(data):
        return ("no oracle gate and redump both on these bytes (--oracle-gate)")
    # appended to the verdict store only for a request that may keep it
    audit = _verdict.contract_audit(data, arch, keep=_verdict._can_record())
    if audit.get("state") not in ("clean", "n/a"):
        return "NVIDIA's contract audit: %s (%s)" % (audit.get("state"), audit.get("reason"))
    return None


def _regcount_why(data, dump_dir, args) -> str | None:
    """--set-regcount may only raise a kernel's count over the dumped input's."""
    specs = _parse_regcount_specs(getattr(args, "set_regcount", None))
    if not specs:
        return None
    from kerneltools.sassedit.reschedule import declared_regcount
    for kernel, value in specs:
        before = [declared_regcount(b, kernel)
                  for b in (p.read_bytes() for p in Path(dump_dir).glob("*/cubin.cubin"))
                  if ".text." + kernel in (_verdict.text_sections(b) or {})]
        if not before or value < max(before):
            return "--set-regcount %s=%d is not a raise over the input" % (kernel, value)
    return None


# the reason when the kernel an edit started from has no verified record here
_INPUT_UNVERIFIED = ("the input kernel is not verified here (a kernel is verified only "
                     "when this machine compiled it or a checked edit here made it, and "
                     "no check was relaxed on it since)")


def _why_hint(why: str | None) -> str | None:
    why = why or ""
    # a lowered input: only a fresh start from the compiled build can come out verified
    if (_INPUT_UNVERIFIED in why or "neither verified nor judged" in why
            or "input reads below_contract" in why):
        return "input"
    if why in ("--force", "--sched-force-unproven") or why.startswith("a check was relaxed"):
        return "relaxed"
    if "below NVIDIA's contract" in why:
        return "contract"
    # another preset filled the rows: naming none is the fix
    if _verdict.preset_why(why):
        return "preset"
    # a reason the store kept before release K names the preset by its old name
    if "outside %s's fill" % _sched.VERIFIED_MODE in why or "outside exact_safe's fill" in why:
        return "schedule"
    return None  # DEFERRED_WHY: explain() maps it


def _verified_fill(checked) -> bool:
    """``schedule_checked`` names the fill a verified record needs (an old name counts as its new one)."""
    try:
        return _sched.canonical_mode(checked) == _sched.VERIFIED_MODE
    except ValueError:
        return False


def unverified_why(data: bytes, rows, arch: str) -> str | None:
    """None when every .text section of ``data`` is verified words for ``arch``, or words
    nvidia_mimicry's fill judged over verified pre-edit words, each declaring at least a verified
    parent's registers."""
    secs = _verdict.text_sections(data)
    if not secs:
        return "the output is not a cubin with .text sections"
    parents = _verdict.VerifiedParents(arch)
    checked = {}
    for r in rows:
        if not r.get("changed"):
            continue
        if not _verified_fill(r.get("schedule_checked")):
            if r.get("sched_mode") and _verified_fill(r["sched_mode"]):
                # the fill ran, so "mode nvidia_mimicry" read as a contradiction: name what it did not cover
                how = ("the fill ran, but a row it kept as the compiler wrote it no longer holds the "
                       "compiler's word, or a row carries a raw control word")
            elif r.get("sched_mode"):
                how = "mode %s" % r["sched_mode"]
            else:
                how = "no fill ran: its rows were pinned or kept as written"
            return "%s changed outside %s's fill (%s)" % (r.get("id"), _sched.VERIFIED_MODE, how)
        source = str(r.get("current_sha256"))
        if not parents.verifies(source):
            return "%s: %s" % (r.get("id"), _INPUT_UNVERIFIED)
        key = (r.get("kernel") or None, r.get("assembled_sha256"))
        checked.setdefault(key, []).append(source)
    # Older reports name no kernel. Then every edit to the same words must vouch.
    named = any(k for k, _ in checked)
    counts = _verdict.declared_regcounts(data, (name[6:] for name in secs))
    for section, words in secs.items():
        name = section[6:]
        sha = _verdict.sha256(words)
        refs = checked.get((name if named else None, sha))
        rc = counts[name]
        # A successful allocation check already establishes that these words
        # have a verified parent. Ask about the words alone only to explain a refusal.
        if rc is not None and all(parents.verifies(ref, rc) for ref in refs or [sha]):
            continue
        if not refs and not parents.verifies(sha):
            return "%s: words neither verified nor judged by %s" % (name, _sched.VERIFIED_MODE)
        if rc is None:
            return "%s: its declared register count cannot be read" % name
        return ("%s declares %d registers, fewer than every verified parent of its words "
                "(or their records keep no register count)" % (name, rc))
    return None


def cmd_apply_project(args: argparse.Namespace) -> int:
    """Assemble pending workspace edits, apply them to the bundle's cubins and redump to a fresh
    directory, refusing to write anything when a preflight guard fails. The oracle gate's nvdisasm pass
    may start early beside the last kernel's exact audit (gate_prewarm.py), and ends with this call."""
    with _gate_prewarm.scope(args):
        return _apply_project(args)


def _apply_project(args: argparse.Namespace) -> int:
    dump_dir = Path(args.dir)
    timer = _common._timer_from_args(args)
    try:
        if getattr(args, "defer_verify", False) and getattr(args, "oracle_gate", False):
            raise ValueError(
                "--defer-verify and --oracle-gate are mutually exclusive: the "
                "gate either runs inline or is staged for verify-applied")
        # --sched-mode is the request's preset, which never names a lowering; unset, the global default
        # (KG_SCHED_DEFAULT), then the built-in one. A caller that holds the grant (an inline-SASS build,
        # or one text-edit or insert that names a lowering) passes its block's or edit's own preset, so
        # the apply takes it at that level. The fact says what ran and where it came from
        spelled = getattr(args, "sched_mode", None)
        choice = (_sched.resolve_mode(spelled) if _session.unsafe_grant() is not None
                  else _sched.resolve_mode(request=spelled))
        args.sched_mode = choice.mode
        _session.note("sched_preset", choice.report())
        with timer.phase("parse-redump-expectations"):
            explicit_cubin_expectations = _redump.parse_cubin_expectations(args.expect_redump_cubin)
            explicit_kernel_expectations = _redump.parse_kernel_expectations(args.expect_redump_kernel)
        with timer.phase("session-preflight"):
            _project._run_session_preflight(args, dump_dir)
        redump_dir = Path(args.redump_dir)
        if redump_dir.exists():
            raise ValueError(f"{redump_dir}: redump destination already exists")
        with timer.phase("dump-preflight"):
            _changes._run_dump_preflight(args, dump_dir)
        with timer.phase("manifest-check"):
            _project._verify_manifest_expectations(dump_dir, args)
        with timer.phase("initial-change-report"):
            initial_change_report = _changes._dump_change_report(dump_dir, force=bool(args.force))
        with timer.phase("workspace-status"):
            workspace_status = _status._project_workspace_status_rows(dump_dir, initial_change_report)
        status_report = {"dump_dir": str(dump_dir), **workspace_status}
        assemble_report, pending = _redump._project_workspace_assemble_plan(
            dump_dir,
            status_report,
            force=bool(args.force),
            strict_defuse=bool(getattr(args, "strict_defuse", False)),
            timer=timer,
            sched_tiers=_sched._sched_tiers_for(
                getattr(args, "sched_min_tier", None),
                getattr(args, "sched_max_tier", None)),
            sched_mode=str(getattr(args, "sched_mode", _sched.DEFAULT_SCHED_MODE)),
            sched_prune_stale=bool(getattr(args, "sched_prune_stale", False)),
            sched_merge_opt=bool(getattr(args, "sched_merge_opt", False)),
            sched_vouch_inserted_windows=bool(
                getattr(args, "sched_vouch_inserted_windows", False)),
            sched_waive_pristine=bool(getattr(args, "sched_waive_pristine", False)),
            sched_waive_pristine_floors=bool(
                getattr(args, "sched_waive_pristine_floors", False)),
            sched_accept_pristine_pairs=bool(getattr(args, "sched_accept_pristine_pairs", False)),
            sched_force_unproven=bool(getattr(args, "sched_force_unproven", False)),
            sched_freed_stall_floor=bool(getattr(args, "sched_freed_stall_floor", False)),
            sched_kept_words=bool(getattr(args, "sched_kept_words", True)),
            sched_inserted_stores_private=bool(
                getattr(args, "sched_inserted_stores_private", False)),
            sched_allow_fence_reorder=bool(
                getattr(args, "sched_allow_fence_reorder", False)),
        )
        prewrite_change_report = _redump._project_prewrite_change_report(dump_dir, args, pending, timer=timer)
        with timer.phase("write-workspace-pending"):
            _plan._write_workspace_pending(pending)
        with timer.phase("final-dump-preflight"):
            _changes._run_dump_preflight(args, dump_dir)
        with timer.phase("final-change-report"):
            final_change_report = _changes._dump_change_report(dump_dir, force=bool(args.force))
        projected_surface = _redump._change_report_surface(prewrite_change_report)
        actual_surface = _redump._change_report_surface(final_change_report)
        if actual_surface != projected_surface:
            raise ValueError(
                f"{dump_dir}: final changed surface changed after prewrite validation: "
                f"projected cubins={list(projected_surface[0])}, "
                f"actual cubins={list(actual_surface[0])}, "
                f"projected kernels={list(projected_surface[1])}, "
                f"actual kernels={list(actual_surface[1])}"
            )
        with timer.phase("redump-expectation-plan"):
            cubin_expectations = _redump._merge_redump_cubin_expectations(
                explicit_cubin_expectations,
                _redump._change_report_redump_cubin_expectations(dump_dir, final_change_report),
            )
            kernel_expectations = _redump._merge_redump_kernel_expectations(
                explicit_kernel_expectations,
                _redump._change_report_redump_kernel_expectations(dump_dir, final_change_report),
            )
        with timer.phase("final-workspace-status"):
            final_workspace_status = _status._project_workspace_status_rows(dump_dir, final_change_report)
        with timer.phase("final-bundle-fingerprint"):
            final_bundle_fingerprint = _project._project_bundle_fingerprint(dump_dir)
        final_status_report = _status._project_status_payload(
            shown_dump_dir=dump_dir, change_report=final_change_report,
            workspace=final_workspace_status, bundle_fingerprint=final_bundle_fingerprint,
        )
        final_assemble_report = _redump._empty_assemble_report(dump_dir)
        final_plan_report = _redump._project_plan_payload(
            dump_dir, final_status_report, final_assemble_report, final_change_report,
            cubin_expectations, kernel_expectations,
        )
        with timer.phase("write-project-reports"):
            written_reports = _status._write_project_bundle_reports(
                dump_dir, args, status_report=final_status_report, plan_report=final_plan_report,
                timer=timer,
            )
        # --line-map: one map per changed kernel from the final workspace state; untagged new rows skip
        # it with a note
        line_maps: list[tuple[str, str, Path]] = []
        if getattr(args, "line_map", False):
            with timer.phase("line-map-build"):
                line_maps, line_map_notes = _build_project_line_maps(
                    dump_dir, final_change_report, args.out)
            _line_map_fact()["skipped"].extend(line_map_notes)
            for note in line_map_notes:
                _session.emit(note)
            if line_maps:
                # full-coverage byte-verify: every kernel's .text unchanged, untouched kernels included
                with timer.phase("line-map-verify-plan"):
                    kernel_expectations = _redump._merge_redump_kernel_expectations(
                        kernel_expectations,
                        _all_workspace_kernel_expectations(
                            dump_dir, final_change_report))
        rc = _apply_redump_checked(
            args, dump_dir, cubin_expectations, kernel_expectations,
            timer=timer, line_maps=line_maps,
            assemble_report=assemble_report)
    except (OSError, ValueError) as exc:
        _session.note_error(exc)
        _session.emit(f"error: {exc}", file=sys.stderr)
        if (getattr(exc, "kind", None) in ("registers", "sched", "hazard", "truncated", "oracle")
                and getattr(exc, "force_words_available", True)):
            _session.emit("For an unverified trial in one original slot, keep the input's register count and use "
                          "kbox sass text INPUT.cubin ROW 'SASS' --kernel NAME --force-words -o trial.cubin",
                          file=sys.stderr)
        return _common.refusal_exit(exc)
    if rc:
        return rc
    # post-apply re-stamp: re-sync the workspace rows to the bins this apply refreshed, then refresh the
    # snapshots
    restamped: list[str] = []
    try:
        # kernels assembled this run read "staged"; previously staged rows have the same shape, so the
        # re-stamp heals both, its assemble check proving each pairing first
        assembled_ids = sorted(
            {str(item) for item in assemble_report.get("changed_kernels", [])}
            | {str(item) for item in final_workspace_status.get("workspace_staged", [])}
        )
        with timer.phase("workspace-restamp"):
            restamped = _plan._restamp_workspace_after_apply(dump_dir, assembled_ids)
        if restamped:
            with timer.phase("post-restamp-report-refresh"):
                refreshed_change_report = _changes._dump_change_report(dump_dir, force=bool(args.force))
                refreshed_status_report = _status._project_status_payload(
                    shown_dump_dir=dump_dir, change_report=refreshed_change_report,
                    workspace=_status._project_workspace_status_rows(dump_dir, refreshed_change_report),
                    bundle_fingerprint=_project._project_bundle_fingerprint(dump_dir),
                )
                refreshed_plan_report = _redump._project_plan_payload(
                    dump_dir, refreshed_status_report, final_assemble_report,
                    refreshed_change_report, cubin_expectations, kernel_expectations,
                )
                written_reports = _status._write_project_bundle_reports(
                    dump_dir, args, status_report=refreshed_status_report,
                    plan_report=refreshed_plan_report, timer=timer,
                )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: applied and redumped successfully, but the post-apply workspace "
            f"re-stamp failed: {exc}", rc=1, file=sys.stderr)
    # the .reuse flags the plans cleared, recorded and printed only now that no gate of the apply can refuse
    _plan.record_reuse_notes(pending)
    _session.emit(
        f"applied project: assembled {assemble_report['changed_kernel_count']} workspace source(s), "
        f"changed cubins {','.join(final_change_report['changed_cubins']) or '-'}, "
        f"changed kernels {','.join(final_change_report['changed_kernels']) or '-'}, "
        f"verified {len(cubin_expectations)} cubin(s) and {len(kernel_expectations)} kernel(s), "
        f"re-stamped {len(restamped)} workspace row(s), "
        f"refreshed {','.join(written_reports)}"
    )
    _common._print_timings(args, timer)
    return 0
