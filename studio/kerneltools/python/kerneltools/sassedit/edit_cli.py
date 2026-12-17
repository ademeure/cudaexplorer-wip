"""The ``kbox sass`` edit verbs: disassemble a cubin with its control bits, edit rows by control field
or SASS text, and write a patched cubin that nvdisasm accepts. The pinned-control hazard gate is
edit_gate.py; ``insert`` and ``delete`` are resize.py."""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import contextvars
import difflib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter

from kerneltools import sass_verbs as _sass_verbs
from rsi_core import nvdisasm as nvd
from rsi_core import nvinfo_notes


def read_file(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError("file not found: %s" % path) from None


CONTROL_SPAN_KEY = ("// control span {S<stall> [Y] W<sb|-> R<sb|-> B<sb,..|->}: S = stall cycles "
                    "before the next issue | Y = the warp may yield (raw yield bit 0) | W/R = the "
                    "write/read scoreboard this row sets (- = none) | B = the scoreboards it waits "
                    "on | .reuse on an operand = its reuse bit")

LIVE_KEY = ("// live=<n>: registers occupied at this row (GPR+PRED+UGPR+UPRED), NVIDIA's "
            "nvdisasm -plr count, KernelScope's live column | live=? = nvdisasm printed no "
            "-plr row for it (the trailing NOP pad after the kernel's last counted row)")

# analyze's safe column when safe_stall is None, keyed by safe_stall_basis
_SAFE_TAG = {"scoreboard": "SB", "no-data": "?", "control": "-", "fixed-over-15": ">15",
             "contract-unknown": "C?", "no-tables": "T?"}


def nvdisasm_bin():
    """The nvdisasm every call runs (rsi_core.nvdisasm.path), or None."""
    try:
        return nvd.path()
    except nvd.Unavailable:
        return None


def _nvdisasm_why():
    """Why no nvdisasm resolves (the door's words), or ''."""
    try:
        nvd.path()
        return ""
    except nvd.Unavailable as exc:
        return str(exc)


def _gate_budget(src) -> int:
    """Seconds for the gate's pass over ``src`` (a path or the bytes): -g -hex pads every row to the
    cubin's longest symbol, so a whole library cubin (TE's 84 MB, 2.7 GB of text) takes about a minute
    alone; 2 s per MB, 60 at least."""
    try:
        size = len(src) if isinstance(src, (bytes, bytearray, memoryview)) else os.path.getsize(src)
        return max(60, size >> 19)
    except OSError:
        return 60


_GATE_LISTING: "contextvars.ContextVar" = contextvars.ContextVar("kbox_gate_listing", default=None)


@contextlib.contextmanager
def gate_listing(lists_clean):
    """While open, an oracle gate in this context asks ``lists_clean(src)`` first, with the path or bytes it
    judges, for a caller that lists those same bytes next with a listing nvdisasm decodes just as strictly
    (KernelScope's version snapshot, whose -gi -hex pass is then the gate's). So one nvdisasm run serves
    both. Only True accepts. Any other answer, or an exception, leaves the verdict to the gate's own pass,
    except a TimeoutError: that is the caller's deadline, which the gate's own pass would run past."""
    token = _GATE_LISTING.set(lists_clean)
    try:
        yield
    finally:
        _GATE_LISTING.reset(token)


_GATE_STEPS: "contextvars.ContextVar" = contextvars.ContextVar("kbox_gate_steps", default=None)


@contextlib.contextmanager
def gate_steps(steps: dict):
    """While open, an oracle gate in this context adds the ms of each step it takes to ``steps``, by name:
    ``listing`` (the gate_listing caller's pass), ``keep-listed`` (keeping that listing for the bytes'
    variants) and ``own-pass`` (the gate's own pass, when no caller's listing accepted the bytes). The
    apply's gate thread is timed this way, so its timings say where a slow gate spent its time."""
    token = _GATE_STEPS.set(steps)
    try:
        yield
    finally:
        _GATE_STEPS.reset(token)


@contextlib.contextmanager
def _step(name):
    steps = _GATE_STEPS.get()
    started = time.perf_counter()
    try:
        yield
    finally:
        if steps is not None:
            steps[name] = steps.get(name, 0.0) + (time.perf_counter() - started) * 1e3


class GateNotRun(str):
    """The oracle gate's refusal when nvdisasm judged nothing: it was missing or its slots broken,
    it never started, a signal killed it (the "signal" tag, or any negative return code), it ran out of
    memory (its own allocation-failure words, rsi_core.nvdisasm ALLOC_FAILED_RE), it timed out or was
    cancelled, or its binary was replaced during the pass. It
    refuses as any refusal's words do; a caller that records verdicts tells it from a rejection of
    the bytes by its type, and records none (kernelscope's deferred check: interrupted)."""


#: rsi_core.nvdisasm.Error tags of a run that judged nothing; "exit", "error-lines" and "output-cap"
#: are its answer about the bytes, whereas "signal" (OOM/SIGTERM) killed nvdisasm before it judged.
_NOT_RUN_TAGS = frozenset({"spawn", "signal", "timeout", "admission-timeout", "run-timeout", "cancelled"})


def oracle_gate(out_path, strict_identity=False):
    """nvdisasm is the encoding oracle; it prints 'nvdisasm error' yet exits 0 on a reserved encoding.
    A missing nvdisasm or a timeout refuses too: an unchecked cubin must not reach a GPU. Returns the
    error text, a GateNotRun when nvdisasm judged nothing, or None. ``out_path`` may also be the
    bytes themselves. Inside gate_listing, the
    caller's ``lists_clean`` is asked first, and only its True accepts; a refusal always comes from
    this gate's own pass, even inside gate_listing, so its words never depend on the caller. When the
    caller's whole pass does not accept the bytes (it refused them, could not run, or raised), the own
    pass is nvdisasm's own -g -hex run over the whole cubin, with no word-mode acceptance, no rendering and
    no listing the door already holds:
    a whole pass that ran and refused, or could not run, is never overridden in the same call. So
    inside gate_listing every instruction variant is accepted only by a whole-cubin listing, and the
    word-mode acceptance below (ctrl_delta.accepts) is KernelBox's own gate's, with no caller. Bytes
    that caller's listing accepts are kept for their variants as below, from that listing as the
    door holds it (ctrl_delta.keep_listed), so its one run serves the gate, the version snapshot
    and the variants' renderings. Bytes
    pass at once when this session's gate accepted them under the nvdisasm in use, or when they
    differ from bytes it
    accepted only inside .text words, each changed word read as legal and none that a relocation or
    the kernel's .nv.info names or that is PC-relative (an instruction variant: ctrl_delta.accepts,
    which writes nothing, runs nvdisasm only in a word-mode call on a fork-server decoder already
    up for such words the store does not hold, and asks no question at all of bytes of a length the
    gate keeps none of, or of stall-only variants). Otherwise the gate asks the door for the
    whole-cubin pass, which answers from its memo or store when it holds that listing, as on main.
    On a miss, bytes that differ from bytes this gate accepted only in scheduling bits, with
    word-mode readings in the store that show each changed word legal and the instruction it was,
    every other byte being one the whole-cubin pass already read, have that listing rendered from
    the accepted bytes' listing instead of run (ctrl_delta.judge). The door keeps the rendering as
    it keeps a run, as main's gate stored its pass. Anything else, a word refused or not yet read
    included, runs the pass, whose words a refusal quotes. The nvdisasm in use, its bytes and its
    file as the door reads them (ctrl_delta.fence), is read once before the gate's answer, where a
    failed read refuses with its own error as main's door does, and once after it: a binary
    replaced meanwhile refuses, and only bytes the same binary accepted throughout stay with this
    session's gate, so their variants are judged next by their words or rendered (a failed last
    read keeps nothing and leaves the verdict, as main has no such read). Where the door keeps no
    listing ($NVDISASM_CACHE=0, a request that keeps nothing), main reads no identity, so a failed
    first read runs main's gate unchanged, and so does any gate over a path, which judges nothing
    here: neither reads the binary after the pass. ``strict_identity`` makes a failed first
    read refuse where the door keeps no listing too: a check that keeps nothing passes it when the
    apply it stands for keeps listings (linked_edit.check_function). The instrumentation readback pass
    reuses this verdict (the door's store keys it on the cubin and nvdisasm bytes)."""
    lists_clean = _GATE_LISTING.get()
    if lists_clean is not None:
        try:
            with _step("listing"):
                listed = lists_clean(out_path) is True
        except TimeoutError:
            raise
        except Exception:  # noqa: BLE001 - the gate's own pass judges
            listed = False
        if listed:
            if isinstance(out_path, (bytes, bytearray, memoryview)):
                # kept for their variants as the gate's own pass keeps them, from the listing that
                # caller's pass left in the door, so no second run
                from kerneltools.sassedit import ctrl_delta as _ctrl_delta
                with _step("keep-listed"):
                    _ctrl_delta.keep_listed(out_path)
            return None
    with _step("own-pass"):
        return _own_pass(out_path, strict_identity=strict_identity, by_words=lists_clean is None)


def _own_pass(out_path, strict_identity=False, by_words=True):
    """oracle_gate's own pass over ``out_path``, when no caller's listing accepted it. ``strict_identity`` is
    oracle_gate's. ``by_words`` False, after a caller's whole pass failed, runs nvdisasm itself: no word-mode
    acceptance, no stall-only rendering and no listing the door already holds, which may be one a producer made
    (cache=False). That run keeps nothing, and its verdict stands only if the binary was the same throughout."""
    from kerneltools.sassedit import ctrl_delta as _ctrl_delta
    make = keep = binary = None
    try:
        try:
            binary = nvd.identity_key()     # main's first read is the door's where it keeps listings
        except nvd.Unavailable:
            if strict_identity or nvd.cache_on():
                raise                       # so its failure refuses alike
        if binary is not None and isinstance(out_path, (bytes, bytearray, memoryview)):
            make, keep = _ctrl_delta.judge(out_path, binary[0])
            if not by_words:
                make = None
            elif make is not None and _ctrl_delta.accepts(out_path, binary):
                return None
        listing = nvd.disasm(out_path, "-g", "-hex", timeout=_gate_budget(out_path), make=make, cache=by_words)
    except nvd.Unavailable as exc:
        if exc.tag != "binary":         # no identity, or a broken slot dir: no verdict either
            return GateNotRun(f"nvdisasm oracle gate failed: {exc}")
        return GateNotRun("nvdisasm not found — the encoding oracle is REQUIRED (%s). "
                          "Fix: %s (or set $CUDA_HOME)" % (exc, nvd.FIX))
    except nvd.Error as exc:            # a failure is final: never a second, unadmitted run
        words = f"nvdisasm oracle gate failed: {exc.stderr or exc}"
        not_run = (exc.tag in _NOT_RUN_TAGS or (exc.returncode is not None and exc.returncode < 0)
                   or bool(nvd.process.ALLOC_FAILED_RE.search(str(exc.stderr or exc))))
        return GateNotRun(words) if not_run else words
    kept = keep is not None and nvd.kept_listing()
    if binary is None or (by_words and not kept):
        return None                     # nothing to keep: main's gate, which reads no more
    now = _ctrl_delta.fence()           # read last, once the gate's answer is in
    if now is not None and _ctrl_delta.replaced(binary, now):
        return GateNotRun("nvdisasm oracle gate failed: the nvdisasm binary was replaced while the "
                          "gate ran its pass, so its verdict does not stand")
    if kept and now == binary:
        keep(listing)
    return None


def oracle_gate_bytes(data, dir=None, strict_identity=False):
    """Judge ``data`` itself: the verdict binds to the bytes the caller hashes, never to a path a
    concurrent writer could swap. The door hands nvdisasm the bytes in a memfd where Linux has one,
    which a tool sandbox that grants no temp dir (KernelScope's public serve) still lets it read;
    ``dir`` names where a private temp file goes otherwise. ``strict_identity`` is oracle_gate's."""
    def gate(x):   # oracle_gate is called with one argument unless the caller asks for more
        return oracle_gate(x, strict_identity=True) if strict_identity else oracle_gate(x)
    if dir is None and sys.platform.startswith("linux") and hasattr(os, "memfd_create"):
        return gate(bytes(data))
    fd, tmp = tempfile.mkstemp(prefix=".gate-", suffix=".tmp", dir=dir or tempfile.gettempdir())
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return gate(tmp)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def gate_refusal_words(bad, what: str = "patched") -> str:
    """How a refusal of the oracle gate begins, for the ``what`` (patched, resized, edited) encoding: a GateNotRun
    judged nothing, so it never says nvdisasm rejected."""
    return (f"the oracle gate could not judge the {what} encoding" if isinstance(bad, GateNotRun)
            else f"nvdisasm rejects the {what} encoding")


def gated_write(out_path, data, src=None, judged=None, kinds=()):
    """Oracle-gate, then atomically replace ``out_path``: a refusal never destroys an existing file.
    ``judged``: an apply-project gate verdict that already accepted exactly ``data`` (no second gate).
    Returns the error text or None. linked_edit.check_function makes the same judgements without the
    write, so a judgement added here goes there too."""
    from kerneltools.sassedit import verdict as _verdict
    # Prefer the caller's original bytes. Resolve a path once, before an in-place write.
    base, src_sha = _verdict._input_bytes_and_sha(src) if src is not None else (None, None)
    # the register budget backstop (regbudget.py): the writer writes exactly ``data``, so a count that
    # must rise refuses here
    from kerneltools.sassedit import regbudget as _rb
    try:
        # bytes with no kernel sections name no registers; whether they are a cubin is the oracle's call
        if _verdict.text_sections(data):
            _rb.check_cubin(data, base, grow=False)
    except ValueError as exc:
        msg = "%s (nothing written to %s)" % (exc, out_path)
        _session.refuse("error: " + msg, rc=2, kind="registers", file=sys.stderr)
        return msg
    def gate(tmp):
        bad = oracle_gate(tmp)
        if bad:
            _session.refuse("error: %s (nothing written to %s):\n%s" % (gate_refusal_words(bad), out_path, bad),
                            rc=2, kind="oracle", file=sys.stderr)
        return bad
    # apply-project's verdict on exactly these bytes stands for the oracle gate: no second run
    return _verdict.write_cubin(out_path, data, gate=None if gated_by(judged, data) else gate,
                                tool="sass edit", kinds=list(kinds), inputs=[src_sha] if src_sha else [],
                                base=base)


def write_patched(out_path, data, kernel, words, *, kinds=(), raise_count=False):
    """The one-row writes (control, text): ``data`` with ``kernel``'s ``words`` patched in (cubin.patch_words),
    with ``raise_count`` the register budget, which raises the declared count a new register needs as an apply
    does (regbudget.py), then gated_write to ``out_path``. The write's the reported case clears are recorded and printed
    only once every one of these gates has passed (reuse_cache.record_notes), so a refused edit leaves no line
    an identity gate would read. -> (None, or the refusal's return code; the counts the budget raised)."""
    reuse_notes: list = []
    patched = _cubin.patch_words(data, kernel, words, notes=reuse_notes)
    raised = None
    if raise_count:
        from kerneltools.sassedit import regbudget as _rb
        try:
            patched, raised = _rb.check_cubin(patched, data)
        except ValueError as exc:
            return _session.refuse("error: %s (nothing written to %s)" % (exc, out_path), rc=2,
                                   file=sys.stderr), None
    if gated_write(out_path, patched, src=data, kinds=kinds):
        return 2, None
    _reuse.record_notes(reuse_notes, file=sys.stderr)
    return None, raised


def offer_force_words(*, check=False):
    retry = ("replace --check with --force-words -o trial.cubin. Omit --sched and --ctrl-mode pins"
             if check else "retry with --force-words and omit --sched, --auto-stall and --ctrl-mode pins")
    _session.emit(f"To try the exact bits in the original slots, {retry}. The output is unverified.", file=sys.stderr)


def _trial_refusal(exc, *, check):
    if check or hasattr(exc, "force_words_available"):
        return getattr(exc, "force_words_available", False)
    if isinstance(exc, _gate.CheckUnavailable):
        return True
    if getattr(exc, "kind", None) in ("hazard", "registers", "truncated", "oracle"):
        return True
    words = str(exc)
    return any(term in words for term in (
        _cubin.UNENCODABLE_YIELD, "register budget:", "not an encodable control word",
        "scoreboard slot", "W6: scoreboard index", "R6: scoreboard index",
        "no valid schedule", "oracle gate failed", "RAW=0x"))


def gated_by(judged, data) -> bool:
    """``judged`` (apply-project's ``gate`` fact) accepted exactly ``data``."""
    from kerneltools.sassedit import verdict as _verdict
    return isinstance(judged, dict) and judged.get("accepts") is True \
        and judged.get("sha256") == _verdict.sha256(data)


_TEXT_SECTION_RE = re.compile(r"\.text\.([^\s,:\"]+)")


def _filter_kernel_listing(sass, kernel):
    """nvdisasm restarts offsets per section, so another kernel's rows would map onto this kernel's
    words."""
    out, keep, saw_section = [], True, False
    for line in sass.splitlines():
        m = _TEXT_SECTION_RE.search(line)
        if m:
            saw_section = True
            keep = (m.group(1) == kernel)
        if keep:
            out.append(line)
    if not saw_section:  # no section markers: keep the whole listing
        return sass
    return "\n".join(out) + ("\n" if out else "")


def disasm_text(cubin_path, kernel=None, data=None):
    return _disasm_text_why(cubin_path, kernel, data)[0]


def _disasm_text_why(cubin_path, kernel=None, data=None):
    """``(listing, why)``. ``data`` (the bytes already read) is what gets disassembled, so the listing
    matches the caller's control words. The listing has no label that only a per-instruction table
    accounts for (rsi_core.nvinfo_notes)."""
    try:
        sass = nvd.disasm(cubin_path if data is None else bytes(data), "-c")
    except (nvd.Error, nvd.Unavailable) as exc:
        detail = (getattr(exc, "stderr", "") or "").strip()
        return "", str(exc) + (f" ({detail[-300:]})" if detail and detail not in str(exc) else "")
    if data is None and ".L_" in sass and os.path.isfile(cubin_path):
        # nvdisasm read the path itself, as it always has; the tables are read from it after
        try:
            with open(cubin_path, "rb") as fh:
                data = fh.read()
        except OSError:
            pass        # the listing stays as nvdisasm gave it
    if data is not None:
        sass = nvinfo_notes.without_note_labels(sass, bytes(data))
    if kernel and sass:
        return _filter_kernel_listing(sass, kernel), ""
    return sass, ""


def _no_cubin_arch(explicit):
    """--arch for a verb with no cubin: an explicit one (validated), else rsi_core.target_arch's answer,
    which must have kbox tables. Nothing resolved raises ValueError: no silent sm_120a."""
    if explicit:
        _analyze._require_known_arch(explicit)
        return explicit
    from rsi_core import target_arch
    try:
        t = target_arch.resolve(None, prog="kbox sass", local_runs=True)
    except target_arch.ArchUnresolved as e:
        raise ValueError(str(e)) from None
    if t.arch not in _analyze.KNOWN_ARCHES:
        raise ValueError("the arch resolved to %s (%s), which has no measured tables; pass --arch, "
                         "one of: %s" % (t.arch, t.detail, ", ".join(sorted(_analyze.KNOWN_ARCHES))))
    return t.arch


# refusal texts: why each verb needs kbox's tables
WHY_COST = "cost's cycle model is those tables (rates and latencies), so it has no answer here"
WHY_RESCHEDULE = ("reschedule orders the region by those latency tables (the scheduler of record "
                  "sets the words, but has no order to schedule without them)")
WHY_AUTO_STALL = ("--auto-stall reads its stall from them; drop --auto-stall (the edit is still "
                  "checked by the scheduler of record for this arch), or use text-edit with no "
                  "control span on the row so the scheduler fills it")


def _resolve_arch(explicit, data, need_tables=True, why=None):
    """The cubin's own SM is the arch (analyze.resolve_cubin_arch); input with no SM takes ASSUMED_ARCH
    and says so. ``need_tables`` refuses an arch without kbox tables (tma_ring F1)."""
    arch, assumed = _analyze.resolve_cubin_arch(explicit, data, need_tables=need_tables, why=why)
    if assumed:
        _session.emit("kbox sass: the input names no SM; assuming %s (pass --arch to choose)" % arch,
              file=sys.stderr)
    return arch


def cmd_info(a):
    data = read_file(a.cubin)
    arch = _analyze.cubin_sm(data)
    if arch:
        _session.emit("arch %s (from ELF e_flags)%s" % (
            arch, "" if arch in _analyze.KNOWN_ARCHES else "; no kbox tables for it"))
    ct = _cubin.CubinText(data)
    for name in ct.kernel_names():
        ins = ct.instructions(name)
        _session.emit("kernel %r: %d instructions" % (name, len(ins)))


def _live_counts(data, kernel):
    """``({idx: live registers}, None)`` from nvdisasm -plr on ``data`` (rsi_core.nvdisasm
    life_counts), or ``(None, reason)``: never a guessed 0."""
    try:
        counts, errors = nvd.life_counts(nvd.disasm(bytes(data), *nvd.PLR_COUNT_FLAGS))
    except (OSError, ValueError, nvd.Error, nvd.Unavailable) as e:  # the pass failed, say so
        err = next((ln.strip() for ln in (getattr(e, "stderr", "") or "").splitlines()
                    if ln.strip()), "")
        msg = " ".join(("%s %s" % (e, err)).split())
        return None, "nvdisasm -plr failed: %s" % (msg[:240] or type(e).__name__)
    if kernel in errors:
        return None, "nvdisasm -plr table of %s unparsed: %s" % (kernel, errors[kernel])
    table = counts.get(kernel)
    if table is None:
        return None, "nvdisasm -plr printed no table for %s" % kernel
    odd = sorted(a for a in table if a % _cubin.INSTR_BYTES)
    if odd:
        return None, "nvdisasm -plr row at %#x is not on a %d-byte instruction" % (
            odd[0], _cubin.INSTR_BYTES)
    live = {addr // _cubin.INSTR_BYTES: n for addr, n in table.items()}
    # rows without a count must be the section's padding tail, so `live=?` never hides a gap
    n_words = len(_cubin.CubinText(data).instructions(kernel))
    if live and max(live) >= n_words:
        return None, ("nvdisasm -plr counts row %d of %s, which has %d instructions"
                      % (max(live), kernel, n_words))
    if sorted(live) != list(range(len(live))):
        gap = next(i for i in range(n_words) if i not in live)
        return None, ("nvdisasm -plr has no row for %s row %d but counts a later row "
                      "(a gap, not the padding tail)" % (kernel, gap))
    return live, None


def _uncounted_not_padding(live, sass, n_words):
    """Rows past ``live``'s counted prefix print ``live=?`` as padding, so each must be a NOP; else the
    reason."""
    text = _analyze.disasm_by_idx(sass)
    for i in range(len(live), n_words):
        op = text.get(i)
        if op is None or not re.fullmatch(r"NOP", op):
            return ("nvdisasm -plr has no row for row %d (%s), which is not the trailing NOP pad"
                    % (i, op or "not in the listing"))
    return None


def cmd_disasm(a):
    data = read_file(a.cubin)
    live, why = None, None
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        from rsi_core import mcp, serve_mode
        # the -plr pass runs beside the -c one, on the same bytes as the listing
        fut = None if getattr(a, "no_live", False) else pool.submit(
            mcp.carry_calls(serve_mode.carry_local_memos(_live_counts)), data,
            _cubin.CubinText(data).kernel_name(a.kernel))
        sass = disasm_text(a.cubin, a.kernel, data=data)
        if fut is not None:
            live, why = fut.result()
    if live is not None and sass:
        why = _uncounted_not_padding(live, sass, len(_cubin.CubinText(data).instructions(a.kernel)))
        if why:
            live = None
    # the key for the `// [idx] {span}` annotations: the control bits nvdisasm hides
    _session.emit(CONTROL_SPAN_KEY)
    if sass:
        if live is not None:
            _session.emit(LIVE_KEY)
        elif why:
            _session.emit("// live: not shown: %s" % why)
        _session.emit(_analyze.annotate_sass(sass, data, a.kernel, live=live))
    else:  # no nvdisasm: bytes and decoded control only
        if not getattr(a, "no_live", False):
            _session.emit("// live: not shown: %s" % (why or "no nvdisasm listing"))
        for idx, off, enc in _cubin.CubinText(data).instructions(a.kernel):
            _session.emit("  [%3d] %s  // %s" % (idx, enc.hex(), _cubin.control_str(enc, reuse=True)))


def cmd_diff(a):
    data_a, data_b = read_file(a.cubin_a), read_file(a.cubin_b)
    # the reuse warning reads kbox's tables, so an arch without them gets the diff without it
    arch = _resolve_arch(getattr(a, "arch", None), data_a, need_tables=False)
    # the second cubin must name the same arch
    _resolve_arch(arch, data_b, need_tables=False)
    ia = {i: enc for i, _o, enc in _cubin.CubinText(data_a).instructions(a.kernel)}
    ib = {i: enc for i, _o, enc in _cubin.CubinText(data_b).instructions(a.kernel)}
    da, db = (_analyze.disasm_by_idx(disasm_text(path, a.kernel)) for path in (a.cubin_a, a.cubin_b))
    changed = [i for i in sorted(set(ia) | set(ib)) if ia.get(i) != ib.get(i)]
    if getattr(a, "json", False):
        out = [{"idx": i, "a": da.get(i), "b": db.get(i),
                "a_control": _cubin.control_str(ia[i], reuse=True) if i in ia else None,
                "b_control": _cubin.control_str(ib[i], reuse=True) if i in ib else None} for i in changed]
        _common.emit_json({"changed": out, "n_changed": len(changed),
                          "n_instructions": max(len(ia), len(ib))}, indent=2)
        return
    for i in changed:
        oa = ("%s %s" % (da.get(i, "?"), _cubin.control_str(ia[i], reuse=True))) if i in ia else "(absent)"
        ob = ("%s %s" % (db.get(i, "?"), _cubin.control_str(ib[i], reuse=True))) if i in ib else "(absent)"
        _session.emit("  [%3d] %s\n        ->  %s" % (i, oa, ob))
        if (i in ia and i in ib and da.get(i) and db.get(i)
                and arch in _analyze.KNOWN_ARCHES):  # a silent dual-issue throughput regression
            w = _analyze.reuse_regression(da[i], db[i], _analyze.strip_pred(da[i]).split()[0], arch)
            if w:
                _session.emit("        !! %s" % w)
    _session.emit("\n  %d of %d instruction(s) changed" % (len(changed), max(len(ia), len(ib))))


def _no_nvdisasm(a, cmd):
    """nvdisasm missing: a JSON error under --json (never bare prose on stdout), and rc 3 so a pipeline
    never reads 'no data' as an empty analysis."""
    if getattr(a, "json", False):
        _common.emit_json({"error": "%s needs nvdisasm (not found on PATH)" % cmd})
    return _session.refuse("%s needs nvdisasm (not found)" % cmd, rc=3, file=sys.stderr)


def _analysis_inputs(a, need_tables=True, why=None):
    data = read_file(a.cubin)
    if (getattr(a, "sched", None) or "").strip() == _sched.HARDWARE_MODE:
        from kerneltools.sassedit.reschedule import hardware_arch
        a.arch = hardware_arch(a.arch, data)
    else:
        a.arch = _resolve_arch(a.arch, data, need_tables=need_tables, why=why)
    return data, disasm_text(a.cubin, a.kernel)


def _cost_sources_line(c: dict, cpd: dict, n_rows: int) -> str:
    pb = c.get("peak_basis", {})
    halved = pb.get(_analyze.LAW_BASIS + _analyze.READ_PORT_HALVED, 0)
    return ("  rates and latencies: the timing law (sass-isa/timing/law.json) for %d/%d priced rows%s "
            "and %d/%d chained rows; %s"
            % (pb.get(_analyze.LAW_BASIS, 0), sum(pb.values()),
               (" (+%d at half the law's rate: kbox's read-port model, no .reuse)" % halved)
               if halved else "",
               cpd["basis"].get(_analyze.LAW_BASIS, 0), n_rows,
               "fallbacks (rates: kbox's cost-model class peaks %s; latencies: kbox tables %s); "
               "%d latency unknown (1 cy)"
               % (", ".join(c.get("fallback_forms") or ()) or "none",
                  ", ".join(cpd["fallback_forms"]) or "none", cpd["unknown_insts"])))


def cmd_cost(a):
    data, sass = _analysis_inputs(a, why=WHY_COST)
    if not sass:
        return _no_nvdisasm(a, "cost")
    decoded = _analyze.decode_kernel(sass, data, a.kernel)
    rows = [{"disasm": d["disasm"],
             "pipe": _analyze.pipe_class_of(_analyze.strip_pred(d["disasm"]), a.arch)} for d in decoded]
    c = _analyze.kernel_cost(rows, a.arch)
    cpd = _analyze.critical_path(decoded, a.arch)
    cp = cpd["cycles"]
    thr = c["est_cycles_per_iter"]
    if getattr(a, "json", False):
        _common.emit_json({"throughput_floor": c,
                          # the critical path on NVIDIA's contract latencies, and on the law's silicon
                          # values below it (a lower bound)
                          "latency_floor_cy": cp,
                          "latency_observed_cy": cpd["observed_cycles"],
                          "latency_basis": cpd["basis"],
                          "latency_unknown_insts": cpd["unknown_insts"],
                          "latency_fallback_forms": cpd["fallback_forms"],
                          "per_warp_estimate_cy": max(thr, cp),
                          "bound": "latency" if cp > thr else "throughput"}, indent=2)
        return
    _session.emit("  static PER-WARP cost estimate (the timing law's pipe rates and latencies, NVIDIA's "
          "contract where silicon is below it):")
    _session.emit("  (a) throughput floor — per issue port, cy = inst / peak-rate:")
    for p, info in c["ports"].items():
        bar = " <-- THROUGHPUT BOTTLENECK" if p == c["bottleneck_port"] else ""
        _session.emit("        %-9s %4d inst -> %7.2f port-cy%s"
                      % (p, info["count"], info["port_cycles"], bar))
    if c.get("law"):
        _session.emit("        %-9s %4d inst -> %7.2f cy (one instruction per cycle per SMSP, no dual issue; "
              "every row that runs, NOPs and unknown pipes too)"
              % ("issue", c["issued_insts"], c["issue_floor_cy"]))
        if c.get("n_active_ports", 1) > 1:
            _session.emit("        different pipes overlap, the same pipe serializes (timing law: %s):"
                  % c["law"]["record"])
            _session.emit("        throughput floor = max(bottleneck port, issue) = %.2f cy; a mix with raw "
                          "yield 0 on every row and a 2-cycle pipe saturated runs slower (1.29x in the "
                          "law's 4-warp cells)" % thr)
    elif c.get("n_active_ports", 1) > 1:
        _session.emit("        throughput range: %.2f cy (ports concurrent) .. %.2f cy (every port "
                      "serialized); no timing law for %s, so this tool cannot say where in the range "
                      "it lands" % (c["overlap_floor_cy"], c["serialize_cy"], a.arch))
    _session.emit("  (b) latency — longest dependency chain x each row's result latency (NVIDIA's contract "
          "where silicon is below it): %.0f cy" % cp)
    if cpd["observed_cycles"] != cp:
        _session.emit("      observed lower bound: %.0f cy on the law's silicon latencies below the contract "
              "(observed, never a default)" % cpd["observed_cycles"])
    _session.emit(_cost_sources_line(c, cpd, len(decoded)))
    _session.emit("\n  per-warp estimate: ~%.0f cy = max(throughput %.1f, critical-path %.0f), "
                  "contract-based; %d unknown-pipe inst" % (max(thr, cp), thr, cp, c["unknown_insts"]))
    _session.emit("  NOTE: at high occupancy the SM hides per-warp latency -> THROUGHPUT-bound (a); at low")
    _session.emit("        occupancy (few warps) -> LATENCY-bound (b). FP64 dep-chains tend latency-bound.")


def verify_hazards(data, kernel, arch=None):
    """Every dependency the scheduler of record calls unsafe in a whole kernel, the compiler's own words
    included. It is the edit gate's check (sched_check_words + check_findings), so analyze and the
    gate agree. ``{"ok": True, "hazards": [...]}``, or ``{"ok": False, "error": why}``. When ``data`` is
    the compiler's own untouched output (verdict.compiled), the pairs the scheduler accepts as the
    compiler's own schedule are left out and counted in ``own_accepted``."""
    from kerneltools.sassedit import verdict as _verdict
    try:
        words = _gate.kernel_words(data, kernel)
        own = _verdict.compiled(data)
        sm = _gate._edit_sm(data, arch)
        scope = (_sched_check.original_landings_scope(data, kernel, words, sm)
                 if own and kernel else contextlib.nullcontext())
        with scope:
            rep = _sched.sched_check_words(words, sm=sm, label=kernel or "kernel",
                                           want_scheduler=False, compiled_own=own, compiled_diagnostics=own,
                                           compiled_cubin=data if own and kernel else None)
    except Exception as exc:  # a decoder that does not start (no `sass serve`): unchecked
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    why = _sched_check._check_error(rep)
    if why:
        return {"ok": False, "error": why}
    rows = [r.get("text") or "" for r in rep.get("rows") or []]
    part = _sched.written_unchecked(rep)
    found = _sched.check_findings(rep)
    findings, own = _sched_check.compiled_own_findings(rep, found)
    routed = _sched_check.compiled_own_routed(rep, found)
    return {"ok": True,
            "hazards": [dict(f, line=_gate._hazard_line(f, rows, ctl=_gate._word_ctl(words)))
                        for f in findings],
            **({"own_accepted": own} if own else {}),
            **({"own_routed": routed} if routed else {}),
            # the words' own scoreboard waits not walked: the list may miss those
            **({"unchecked": part} if part else {})}


def ldgsts_hazards(sass, data, kernel=None, arch=None):
    """The kernel's LDGSTS fill-rule findings (ldgsts_guard.py, sm_120 family only) in verify_hazards'
    shape, read from its nvdisasm listing ``sass``."""
    rule_arch = _gate.ldgsts_rule_arch(data, arch)
    if not _ldgsts.applies(rule_arch):
        return {"ok": True, "hazards": []}
    texts, targets = _ldgsts.listing(sass or "")
    try:
        n = len(_cubin.CubinText(data).instructions(kernel))
    except Exception as exc:
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    if len(texts) != n:
        return {"ok": False, "error": "no nvdisasm listing of the kernel lines up with its rows"}
    return {"ok": True, "hazards": [
        {"kind": _sched.LDGSTS_FILL_KIND, "producer": k, "consumer": j, "reg": None,
         "floor": None, "achieved": None, "note": why, "line": _ldgsts.fix_line(why)}
        for j, k, why in _ldgsts.findings(texts, targets, arch=rule_arch)]}


def analysis_hazards(sass, data, kernel=None, arch=None):
    """``(verify_hazards' result, hazards)`` for analyze: the record's findings with the LDGSTS fill
    rule's, one finding per LDGSTS row (the record's verify runs the fill rule too); hazards None when
    either check cannot run."""
    vh = verify_hazards(data, kernel, arch)
    lg = ldgsts_hazards(sass, data, kernel, arch)
    if vh["ok"] and not lg["ok"]:  # the fill rule is part of the verdict: unchecked is unchecked
        vh = {"ok": False, "error": "the LDGSTS fill check: %s" % lg["error"]}
    if not vh["ok"]:
        return vh, None
    rows = {h["consumer"] for h in lg["hazards"]}
    return vh, [h for h in vh["hazards"]
                if not (h["kind"] == _sched.LDGSTS_FILL_KIND and h["consumer"] in rows)] + lg["hazards"]


VERIFY_SOURCE = ("the scheduler of record's verify (sass_sched; the check the edit gate runs) "
                 "and, on sm_120, the LDGSTS fill rule")


def analysis(sass, data, kernel, arch):
    """What analyze computes, for this verb and service.analyze: ``(rows, tables note, verify_hazards'
    result, the hazard keys)``, the keys in the order both replies print them; a row's ``hazard`` says
    the record finds a dependency from it."""
    rows, table_hazards = _analyze.sass_analysis(sass, data, kernel, arch)
    note = _analyze.tables_note(arch)
    advisories = ([] if note else
                  _analyze.control_advisories(_analyze.decode_kernel(sass, data, kernel), arch))
    vh, hazards = analysis_hazards(sass, data, kernel, arch)
    producers = {h["producer"] for h in hazards or ()}
    for r in rows:
        r["hazard"] = r["idx"] in producers
    keys = {"hazards": hazards, "hazards_checked_by": VERIFY_SOURCE if vh["ok"] else None,
            **({} if vh["ok"] else {"hazards_error": vh["error"]}),
            # the words' own waits not walked (an older sass_sched)
            **({"hazards_unchecked": vh["unchecked"]} if vh.get("unchecked") else {}),
            # the pairs left out of ``hazards`` as the compiled kernel's own schedule
            **({"hazards_own_accepted": vh["own_accepted"]} if vh.get("own_accepted") else {}),
            # how many of those the verifier timed over a branch
            **({"hazards_own_routed": vh["own_routed"]} if vh.get("own_routed") else {}),
            "table_hazards": table_hazards, "advisories": advisories}
    return rows, note, vh, keys


def cmd_analyze(a):
    data, sass = _analysis_inputs(a, need_tables=False)
    if not sass:
        return _no_nvdisasm(a, "analyze")
    rows, note, vh, keys = analysis(sass, data, a.kernel, a.arch)
    hazards, table_hazards, advisories = keys["hazards"], keys["table_hazards"], keys["advisories"]
    flagged = {}
    for h in hazards or ():
        flagged.setdefault(h["producer"], []).append(h["consumer"])
    for r in rows:
        r["table_hazard"] = any(h["producer"] == r["idx"] for h in table_hazards)
    pipes = Counter(r["pipe"] for r in rows if r["pipe"])
    if getattr(a, "json", False):
        _common.emit_json({"instructions": rows, **keys,
                           **({"arch": a.arch, "tables_note": note} if note else {}),
                           "pipe_mix": dict(pipes),
                           "n_hazards": len(hazards) if hazards is not None else None}, indent=2)
        return
    n_arch = sum(1 for r in rows if r.get("cross_arch"))
    # the legend: a reader of this output, not of --help, must know what 'safe' means
    _session.emit("  cols: pipe(?=unmeasured) | stall=current scheduler stall | safe=latency-safe min "
          "(a dependent read must wait >= safe cy; SB = variable-latency producer: a dependent read "
          "waits on its write scoreboard, no stall is safe; ? = no measured dependent latency; C? = "
          "NVIDIA's contract unknown, no safety claim; T? = no kbox tables for the arch) | "
          "'<-- UNSAFE' = the scheduler of record's verify finds a dependency from this row "
          "too close (the list below)")
    if note:
        _session.emit("  arch %s: %s" % (a.arch, note))
    for r in rows:
        if r["hazard"]:
            flag = "  <-- UNSAFE -> %s" % ", ".join("[%d]" % c for c in sorted(set(flagged[r["idx"]])))
        elif hazards is None and r["table_hazard"]:
            flag = "  <-- UNDER-STALLED? (table hint, not a verdict)"
        else:
            flag = ""
        _session.emit("  [%3d] %-44s pipe=%-9s stall=%-2d safe=%-2s%s" % (
            r["idx"], r["disasm"][:44], r["pipe"] or "?", r["stall"],
            r["safe_stall"] if r["safe_stall"] is not None
            else _SAFE_TAG.get(r["safe_stall_basis"], "?"), flag))
        if r.get("cross_arch"):
            _session.emit("        ⚠ cross-arch: %s" % r["cross_arch"])
        if r.get("operand_dependent"):
            _session.emit("        ⚠ operand-dependent: %s" % r["operand_dependent"])
    if hazards is not None:
        verdict = "%d unsafe dependenc%s" % (len(hazards), "y" if len(hazards) == 1 else "ies")
    else:
        verdict = "hazards NOT checked"
    _session.emit("\n  %d instructions | pipe mix: %s | %s%s" % (
        len(rows), dict(pipes), verdict,
        " | %d arch-sensitive (vs sm_120a)" % n_arch if n_arch else ""))
    if hazards:
        _session.emit("  unsafe per %s; the compiler's own words can appear here, an edit is refused only "
              "for what it adds:" % VERIFY_SOURCE)
        for h in hazards:
            _session.emit("    " + h["line"])
    elif hazards is None:
        _session.emit("  the scheduler of record could not check this kernel (%s); the %d table hint(s) "
              "above are not a verdict" % (vh["error"], len(table_hazards)))
    if vh.get("own_accepted"):
        _session.emit("  " + _sched_check.own_accepted_line(vh["own_accepted"], vh.get("own_routed", 0)))
    if vh.get("unchecked"):
        _session.emit("  WARNING: the words' own scoreboard waits NOT checked (%s): a read with no "
              "wait may be missing above" % vh["unchecked"])
    if advisories:
        _session.emit("  %d advisory finding(s) — measured control-word semantics, NOT auto-fixed:"
              % len(advisories))
        for adv in advisories:
            _session.emit("    ⚠ %s: %s" % (adv["kind"], adv["detail"]))


def _timing_row_line(name, r):
    c = ("contract %s (%s)" % (r["spacing"], r["contract"]) if r["spacing"] is not None
         else "contract unknown (%s)" % r["contract"])
    if r["observed"] is not None:
        c += "; observed %s %s" % (r["observed"], r["observed_status"])
        if r["unsafe"]:
            c += " (lower bound, unsafe mode only)"
    return "    %-18s %s" % (name + ":", c)


_LOOKUP_ROWS = 5


def _print_timing(info, arch):
    t = info.get("timing") or {}
    rows = sorted((t.get("rows") or {}).items(), key=lambda kv: -kv[1]["floor"])
    for name, r in rows[:_LOOKUP_ROWS]:
        _session.emit(_timing_row_line(name, r))
    if len(rows) > _LOOKUP_ROWS:
        _session.emit("    (+%d more timing rows: --json)" % (len(rows) - _LOOKUP_ROWS))
    ex = t.get("exceptions") or []
    if ex:
        _session.emit("    exceptions:        %s (these readers need more than the safe stall)"
              % ", ".join("%s %s" % (e["field"], e["floor"]) for e in ex))
    if t.get("status") == "contract-unknown":
        _session.emit("    contract unknown on %s: the law's values are silicon observations, "
              "a need, not proof of safety; let the scheduler of record place the stall "
              "(no pinned control)" % arch)


def cmd_lookup(a):
    """An opcode's timing with no cubin, NVIDIA's contract first, for choosing a stall; --json prints
    service.lookup."""
    from kerneltools.sassedit import service as _service
    a.arch = _no_cubin_arch(a.arch)
    # service.lookup refuses an opcode the arch's schema lacks (FFMA2 on sm_120a) rather than answer
    # another arch's data
    info = _service.lookup(a.sass, a.arch)
    pc, port, peak, split = (info["pipe_class"], info["issue_port"],
                             info["peak_inst_per_cy"], info["pipeline_split"])
    if getattr(a, "json", False):
        _common.emit_json(info, indent=2)
        return
    law_classless = pc is None and info.get("throughput_basis") == _analyze.LAW_BASIS
    if pc is None and not law_classless and info["safe_stall"] is None \
            and "mma_result_cycles" not in info:
        _print_unmeasured(a, info)
        return
    _session.emit("  %s (arch %s)" % (a.sass, a.arch))
    lanes = ("; timing-law lanes %s" % "+".join(info["law_units"])) if info.get("law_units") else ""
    if law_classless:  # a no-issue catalog entry the timing law still times (UMOV on sm_103a)
        _session.emit("    pipe class:        none in the pipe catalog  (peak %s inst/cy%s)"
                      % (peak, lanes))
    else:
        _session.emit("    pipe class:        %s  (issue port %s, peak %s inst/cy%s)"
                      % (pc, port, peak, lanes))
    _print_throughput(info)
    _print_latency(info, a.arch)
    _print_timing(info, a.arch)
    for ev in info["evidence"]:
        _session.emit("    record:            %s" % ev)
    if split:
        _session.emit("    pipeline split:    %s" % split.get("split_note", ""))
        _session.emit("                       measured sub-pipes: %s; peak range %s inst/SM/cy" %
                      (split.get("measured_subpipes") or "(aggregate-only)",
                       split.get("peak_inst_per_sm_cy_range")))
    if info["operand_dependent"]:
        _session.emit("    ⚠ operand-dependent: %s" % info["operand_dependent"])
        _session.emit("                       (the stall above is the PEAK/fastest form)")
    if info["cross_arch"]:
        _session.emit("    ⚠ cross-arch:      %s" % info["cross_arch"])


def _print_unmeasured(a, info):
    """An opcode with no pipe class and no safe stall: a control op, a scoreboard producer, or no data."""
    if _analyze.control_no_pipe(a.sass):
        _session.emit("  %s (arch %s): control op — NO execution pipe (scheduler/branch-resolved; "
                      "silicon-measured for BRA/NOP). No throughput interval; keep the compiler's stall."
                      % (a.sass, a.arch))
    elif info["safe_stall_basis"] == "scoreboard":
        _session.emit("  %s (arch %s): variable-latency producer — a dependent read waits on the write "
                      "scoreboard it sets; no stall count is safe. No measured pipe or throughput data."
                      % (a.sass, a.arch))
    else:
        # an unknown opcode is often a typo: suggest the nearest known one
        root = a.sass.split()[0].split(".")[0].upper() if a.sass.split() else ""
        near = difflib.get_close_matches(root, sorted(_analyze.catalog_roots(a.arch)), n=1, cutoff=0.7)
        _session.emit("  %s: no measured data for arch %s (opcode not in the silicon dataset)%s"
                      % (a.sass, a.arch, " — did you mean %s?" % near[0] if near else ""))
        _print_timing(info, a.arch)


def _print_throughput(info):
    lc = info.get("law_cadence")
    one_warp = ("; one warp alone issues one every %s cy (%s), information only"
                % (info["law_one_warp_stall"], info.get("law_one_warp_status"))
                if info.get("law_one_warp_stall") is not None else "")
    if info.get("throughput_source") == "law":
        how = ("timing law cadence %s, %s" % (
            "%s %s" % (lc["value"], lc["unit"]) if lc else "%s cy/op" % info["issue_interval_cy"],
            "silicon-measured" if info["throughput_stall_measured"] else "not directly measured"))
    elif info.get("throughput_basis") == _analyze.LAW_BASIS:
        how = "timing law, " + ("silicon-measured" if info["throughput_stall_measured"]
                                else "DERIVED — the law's rate is %s, not directly measured"
                                % (info.get("throughput_status") or "unknown"))
    else:
        how = ("silicon-measured" if info["throughput_stall_measured"] else "PIPE-CLASS DERIVED — stall "
               "inferred from the pipe (round(4/peak)), not directly measured")
        if info.get("throughput_source") == "tables":
            how += "; fallback: July tables"
    if info.get("law_throughput_stall_inferred") is not None:
        how += ("; the timing law's %s issue interval gives %s, not a default: an unmeasured "
                "value never lowers kbox's" % (info.get("law_throughput_stall_inferred_status"),
                                               info["law_throughput_stall_inferred"]))
    how += one_warp
    if info["throughput_stall"] is None:
        _session.emit("    throughput stall:  unknown — no issue interval stands behind one" + one_warp)
    else:
        _session.emit("    throughput stall:  %s  (%s; %s)" % (
            info["throughput_stall"],
            ("capped: the stall field tops out at 15, the issue interval is %s cy/op per SMSP "
             "with all four SMSPs issuing%s"
             % (info["issue_interval_cy"],
                "; the law's cadence %s %s" % (lc["value"], lc["unit"])
                if lc and info.get("throughput_source") != "law" else ""))
            if info["throughput_stall_capped"]
            else "independent-ILP issue interval — min stall at high occupancy", how))


def _print_latency(info, arch):
    basis = info["safe_stall_basis"]
    if basis == "scoreboard":
        _session.emit("    dependent latency: variable — a dependent read waits on the write scoreboard this "
              "row sets")
        _session.emit("    safe stall:        none — no stall count protects a dependent read of this result")
        if info["min_elapsed_cycles"] is not None:
            _session.emit("    min elapsed:       %d cy — a dependent read measured fresh this long after "
                  "issue with no scoreboard wait" % info["min_elapsed_cycles"])
    elif basis == "fixed-over-15" and "mma_result_cycles" not in info:
        _session.emit("    dependent latency: fixed, longer than the stall field (%s cy); the stalls before "
              "a reader must sum to it" % ((info.get("timing") or {}).get("spacing")))
        _session.emit("    safe stall:        none — longer than the stall field")
    elif basis == "fixed-over-15":
        m = info["mma_result_cycles"]
        law = "observed" in m  # the timing law answered (None = contract unknown)
        ob = m.get("observed") or {}

        def _cy(k, unit=" cy"):
            if m[k] is None:
                # no contract to be below: the silicon value is a lower bound on the need, not an
                # unsafe-mode value
                return "contract unknown%s" % (" (observed %s, a lower bound: wait at least that)"
                                               % ob[k] if ob.get(k) is not None else "")
            o = ob.get(k)
            return "after %s%s%s" % (m[k], unit, " (observed %s)" % o if o is not None and o != m[k] else "")
        _session.emit("    dependent latency: fixed, no scoreboard (a write barrier here is a no-op): "
              "D0/D1 %s, D2/D3 %s (%s accumulator)"
              % (_cy("rows_0_7"), _cy("rows_8_15"), m["accumulator"] or "untyped: the larger"))
        _session.emit("    safe stall:        none — longer than the stall field; the stalls before a "
              "reader must sum to it")
        if m["chain"] is None and not law:
            chain = "interlocked (back to back is correct)"
        elif m["chain"] is None and m["accumulator"] is None:
            chain = "depends on the accumulator type (look up the typed form, e.g. .F32)"
        elif m["chain"] is None:
            chain = _cy("chain", "")
        else:
            chain = "after %d" % m["chain"]
            if ob.get("chain") is not None and ob["chain"] < m["chain"]:
                chain += " (observed %s%s: unsafe mode only)" % (
                    ob["chain"], ", silicon interlock" if ob["chain"] <= 1 else "")
        _session.emit("    next MMA:          D as C %s; D as A/B %s"
              % (chain, "after %d" % m["to_mma_ab"] if m["to_mma_ab"] is not None
                 else "contract unknown" if law
                 else "not measured (wait at least the landing time)"))
    elif basis == "no-data":
        _session.emit("    dependent latency: no data on this arch")
        _session.emit("    safe stall:        unknown — the throughput stall above is NOT latency-safe")
    elif basis == "contract-unknown":
        w = (info.get("timing") or {}).get("observed") or {}
        _session.emit("    dependent latency: the law observed %s cy (%s); NVIDIA's contract is unknown"
              % (w.get("value"), w.get("status")))
        _session.emit("    safe stall:        none — no contract stands behind a stall here")
    else:
        if info.get("safe_stall_source") == "contract":
            how = "NVIDIA's contract, worst reader"
            if info.get("dependent_latency_observed") is not None:
                how += ("; the timing law's silicon value %s is an observed lower bound"
                        % info["dependent_latency_observed"])
        elif info["dependent_latency_estimated"]:
            how = "%s — not measured on this arch" % (
                (info.get("opcode") and _analyze.arch_latency_source(
                    info["opcode"], info.get("arch") or arch))
                or "conservative sm_120a estimate")
        elif info.get("dependent_latency_observed") is not None:
            how = ("NVIDIA's contract; the timing law's silicon value %s is an observed lower "
                   "bound" % info["dependent_latency_observed"])
        elif info.get("dependent_latency_basis") == _analyze.LAW_BASIS:
            how = "timing law"
        else:
            how = "%s — the timing law has no latency that may be the default" % (
                info.get("dependent_latency_basis") or "self-dependent chain — measured")
        if info.get("law_dependent_latency_inferred") is not None:
            how += ("; the timing law's %s value %s is not applied: an unmeasured value never "
                    "lowers the default" % (info.get("law_dependent_latency_inferred_status"),
                                            info["law_dependent_latency_inferred"]))
        _session.emit("    dependent latency: %s  (%s)" % (info["dependent_latency_stall"], how))
        _session.emit("    safe stall:        %s  (%s; latency-safe — correct even if the next inst reads "
              "this result)%s" % (info["safe_stall"], info.get("safe_stall_source"),
                                  " — fallback: %s" % info["fallback"] if info.get("fallback") else ""))


def _require_idx(instrs, idx):
    if not (0 <= idx < len(instrs)):
        raise ValueError("idx %d out of range -- kernel has %d instructions (valid [0,%d])"
                         % (idx, len(instrs), len(instrs) - 1))


def edit_control(cubin, idx, out, *, kernel=None, stall=None, yield_=None,
                 wr_barrier=None, rd_barrier=None, wait_mask=None, reuse=None,
                 allow_hazard=False, force_words=False, word=None):
    """The `control` verb: re-encode row ``idx``'s control fields and write ``out`` through the oracle
    gate; a scheduling change (not reuse alone) passes hazard_gate first. Returns 2 on an oracle refusal."""
    ct = _cubin.CubinText(read_file(cubin))
    instrs = ct.instructions(kernel)
    _require_idx(instrs, idx)
    _, _, enc = instrs[idx]
    if word is not None:
        if force_words is not True:
            raise ValueError("a raw --word requires --force-words and produces an unverified cubin")
        if any(v is not None for v in (stall, yield_, wr_barrier, rd_barrier, wait_mask, reuse)):
            raise ValueError("--word already specifies every control bit. Omit the control flags.")
        from kerneltools.sassedit import force_words as experiment
        enc = experiment.parse_word(word)
    new = _cubin.encode_control(enc, stall=stall, yield_=yield_, wr_barrier=wr_barrier,
                            rd_barrier=rd_barrier, wait_mask=wait_mask, reuse=reuse)
    if force_words is True:
        from kerneltools.sassedit import force_words as experiment
        return experiment.write(out, ct.data, *experiment.prepare(ct.data, kernel, {idx: new}))
    old_c, new_c = _cubin.decode_control(enc), _cubin.decode_control(new)
    before = [int.from_bytes(e, "little") for _i, _o, e in instrs]
    after = list(before)
    after[idx] = int.from_bytes(new, "little")
    if any(old_c[f] != new_c[f] for f in _cubin.SCHED_FIELDS):
        notes = hazard_gate(before, after, data=ct.data, kernel=kernel, edited=[idx],
                            allow_hazard=allow_hazard, out=out)
    else:
        # a reuse-only change moves no dependency, but the walk of the words it writes must still finish.
        # write_patched's patch_words clears the flags the rule must clear afterwards
        notes = shipped_walk_gate(after, sm=_gate._edit_sm(ct.data), label=kernel or "kernel",
                                  allow_hazard=allow_hazard is True, out=out, before=before,
                                  origin_of=lambda i: i, src_data=ct.data, kernel=kernel,
                                  reuse_cleared_elsewhere=True)
    # an --allow-hazard write the gate let through marks its bytes, as text-edit's and insert's do
    refused, _raised = write_patched(out, ct.data, kernel, {idx: new},
                                     kinds=_gate._allowed_kinds(allow_hazard, notes))
    if refused:
        offer_force_words()
        return refused
    _session.emit("patched [%d] control: %s -> %s  wrote %s" % (
        idx, _cubin.control_str(enc, reuse=True), _cubin.control_str(new, reuse=True), out))
    for line in notes:
        _session.emit("  " + line)


def cmd_control(a):
    return edit_control(a.cubin, a.idx, a.out, kernel=a.kernel, stall=a.stall,
                        yield_=a.yield_, wr_barrier=a.wr_barrier,
                        rd_barrier=a.rd_barrier, wait_mask=a.wait_mask,
                        reuse=a.reuse, allow_hazard=a.allow_hazard,
                        force_words=a.force_words, word=a.word)


def _auto_stall(sass: str, arch: str, stall_mode: str = "safe"):
    """(stall, label) for --auto-stall: ``stall_mode`` "safe" (latency-safe, naming the readers it does
    not cover) or "throughput" (the issue interval)."""
    basis = _analyze.safe_stall_basis(sass, arch)
    if stall_mode == "throughput":
        s = _analyze.arch_stall(sass, arch)  # independent-ILP issue interval (a lower bound)
        kind = "throughput-interval"
    else:
        merged = _analyze._merged_safe_stall(sass, arch)
        s = merged["safe_stall"]  # latency-safe: correct even if the next row reads this result
        kind = "latency-safe"
        if s is not None and merged.get("fallback"):
            # no NVIDIA contract on this arch: the July tables answer, raised to the law's observed
            # floor, and say so
            kind = "latency-safe by the %s fallback (no NVIDIA contract on %s)" % (
                merged.get("safe_stall_source") or "tables", arch)
        exc = _analyze.safe_stall_exceptions(sass, arch)
        if exc:
            # NVIDIA spaces some readers further (CS2R -> STG 13): the next row may be one. A
            # fallback keeps its own note in front, so the label still says where the stall came from
            readers = ("except for these readers, which need more: %s"
                       % ", ".join("%s %d" % (e["field"], e["floor"]) for e in exc[:4])
                       + (" (+%d more)" % (len(exc) - 4) if len(exc) > 4 else ""))
            kind = "%s, %s" % (kind, readers) if merged.get("fallback") else \
                "latency-safe " + readers
        if s is None and basis in ("scoreboard", "no-data"):
            # no stall is latency-safe here: say so, and keep at least the issue interval
            s = _analyze.arch_stall(sass, arch)
            kind = ("issue interval: a variable-latency producer, a dependent read waits on its "
                    "write scoreboard" if basis == "scoreboard" else
                    "issue interval, NOT latency-safe: no measured dependent latency on %s" % arch)
        elif s is None and basis == "contract-unknown":
            # NVIDIA's contract is unknown: keep the larger of the issue interval and the law's worst
            # observed floor (a lower bound), and say it is not a contract
            obs = _analyze.law_worst_floor(sass, arch)
            s = min(15, max(_analyze.arch_stall(sass, arch) or 1, obs or 0))
            kind = ("NOT latency-safe: NVIDIA's contract is unknown on %s; the timing law "
                    "observed a worst reader at %s (a lower bound)" % (arch, obs))
    return s, kind


def edit_text(cubin, idx, sass, out, *, kernel=None, arch=None, stall=None,
              auto_stall=False, stall_mode="safe", allow_hazard=False, force_words=False):
    """The `text` verb: replace row ``idx`` by re-assembled ``sass`` (auto-stall, carried scoreboard
    bits), pass hazard_gate, and write ``out`` through the oracle gate. Returns 2 on an oracle refusal."""
    data = read_file(cubin)
    if force_words is True:
        from kerneltools.sassedit import force_words as experiment
        if auto_stall:
            raise ValueError("--force-words preserves the original stall unless you specify --stall. "
                             "Omit --auto-stall.")
        return experiment.write(out, data, *experiment.one_row(data, kernel, idx, sass, arch, stall))
    # --auto-stall reads kbox's tables, so an arch without them refuses only then
    arch = _resolve_arch(arch, data, need_tables=bool(auto_stall), why=WHY_AUTO_STALL)
    ct = _cubin.CubinText(data)
    instrs = ct.instructions(kernel)
    _require_idx(instrs, idx)
    stall = 1 if stall is None else stall
    note = ""
    if auto_stall:
        s, kind = _auto_stall(sass, arch, stall_mode)
        if s is not None:
            stall, note = s, " (auto-stall=%d, %s; %s pipe)" % (s, kind, _analyze.pipe_class_of(sass, arch))
        else:
            note = " (auto-stall: opcode unknown, kept stall=%s)" % stall
    # an atomic gets the kernel's own descriptor pair
    before = [int.from_bytes(row[2], "little") for row in instrs]
    with _hidden_desc.edited_kernel(before) as desc_ctx:
        enc = _cubin.assemble(sass, arch=arch, stall=stall)
    after = before[:idx] + [int.from_bytes(enc, "little")] + before[idx + 1:]
    desc_ctx.check(after)
    # nor may the row read a descriptor pair nothing loaded, or stop loading one another row reads
    from kerneltools.sassedit.junction import kernel_entries
    desc_arch, entries = _gate.ldgsts_rule_arch(data, arch), kernel_entries(data)
    why = _hidden_desc.unloaded_reads_gate(before, after, list(range(len(after))), desc_arch,
                                           label=kernel or "kernel", entry=ct.kernel_name(kernel) in entries)
    if desc_arch and _hidden_desc.is_hidden_desc_arch(desc_arch):     # off them nothing is judged
        _session.note("hidden_desc", {"judged": [] if why else [kernel or "kernel"],
                                      "not_judged": [{"function": kernel or "kernel", "why": why}] if why else []})
    if why:
        _session.emit(f"hidden_desc_pair: not judged: {kernel or 'kernel'}: {why}")
    # carry the replaced row's scoreboard bits: assemble() clears them, and a dropped wait on an
    # earlier load's barrier would issue before the load lands. Extra waits only over-synchronize.
    oldc = _cubin.decode_control(instrs[idx][2])
    carried = {k: v for k, v in (("wait_mask", oldc["wait_mask"]), ("wr_barrier", oldc["wr_barrier"]),
                                 ("rd_barrier", oldc["rd_barrier"]), ("yield_", oldc["yield"]))
               if v != (7 if "barrier" in k else 0)}
    if carried.get("yield_") and stall > 11:
        # S12-S15 with yield is a reserved encoding for some opclasses (sm_120a DFMA); yield never
        # truncates a stall, so dropping it is safe
        del carried["yield_"]
        note += " (dropped carried yield: stall>11 with yield is a reserved encoding for some opclasses)"
    if carried:
        enc = _cubin.encode_control(enc, **carried)
        note += " (carried over original scoreboard bits: %s)" % _cubin.control_str(enc)
    before = [int.from_bytes(e, "little") for _i, _o, e in instrs]

    def check(word):
        after = list(before)
        after[idx] = int.from_bytes(word, "little")
        return _gate._pinned_check(before, after, data=data, kernel=kernel, edited=[idx], arch=arch)

    res = check(enc)
    sets = [k for k in ("wr_barrier", "rd_barrier") if k in carried]
    if sets and any(h["kind"] in ("scoreboard S2", "scoreboard S3") and h["consumer"] == idx
                    for h in res.get("hazards") or res.get("unverified") or ()):
        # the carried scoreboard set landed on an opcode that cannot set one (S2/S3): readers' waits on
        # an idle scoreboard are no-ops, and spacing covers the new row's fixed latency
        enc = _cubin.encode_control(enc, **{k: 7 for k in sets})
        note += " (dropped the carried %s: %s sets no scoreboard)" % (
            "/".join("W" if k == "wr_barrier" else "R" for k in sets),
            _analyze._base_of(_analyze.strip_pred(sass)))
        res = check(enc)
    notes = hazard_gate(None, None, data=data, kernel=kernel, edited=[idx], arch=arch,
                        allow_hazard=allow_hazard, out=out, res=res)
    notes = _text_ldgsts_gate(cubin, ct, kernel, idx, sass, arch=arch,
                              allow_hazard=allow_hazard, out=out) + notes
    refused, raised = write_patched(out, ct.data, kernel, {idx: enc},
                                    kinds=_gate._allowed_kinds(allow_hazard, notes), raise_count=True)
    if refused:
        offer_force_words()
        return refused
    _session.emit("assembled %r -> %s; patched [%d]; wrote %s%s" % (sass, enc.hex(), idx, out, note))
    print_regcount_raised(raised)
    for line in notes:
        _session.emit("  " + line)
    # the assembler cannot emit the operand .reuse cache
    if _analyze.pipe_class_of(sass, arch) == "fma_dual":
        _session.emit("  note: re-assembly drops the operand .reuse cache; if [%d] had .reuse on a "
                      "distinct-source dual-issue fma, its THROUGHPUT may HALVE (1.98 vs 3.86 inst/cy). "
                      "Verify with: diff %s %s" % (idx, cubin, out))


def _text_ldgsts_gate(cubin, ct, kernel, idx, sass, *, arch=None, allow_hazard, out=None):
    """The LDGSTS fill check of a one-row text edit, on the sm_120 family only, and only for a function
    with an LDGSTS (the new row included)."""
    rule_arch = _gate.ldgsts_rule_arch(ct.data, arch)
    if not _ldgsts.applies(rule_arch):
        return []
    words = [int.from_bytes(e, "little") for _i, _o, e in ct.instructions(kernel)]
    texts = targets = None
    try:
        with _session.material(_gate._edit_sm(ct.data, arch)):
            texts = _text._sched_texts(words)
        targets = _ldgsts.pc_targets(texts)
    except Exception:
        texts = None
    if texts is None or "<no-variant>" in texts:
        got, got_targets = _ldgsts.listing(disasm_text(cubin, ct.kernel_name(kernel)))
        if len(got) == len(words):
            texts, targets = got, got_targets
    if texts is None:
        return [] if _ldgsts._root(sass) != "LDGSTS" else _ldgsts_unchecked(
            "the function's rows could not be read", allow_hazard, out)
    readable = [t for t in texts if t != "<no-variant>"]
    if _ldgsts._root(sass) != "LDGSTS" and not _ldgsts.has_ldgsts(readable):
        return []
    why = None
    if len(readable) != len(texts) or not (0 <= idx < len(texts)):
        why = "some of the function's rows could not be read"
    elif _ldgsts._root(sass) in _ldgsts._TRANSFERS:
        why = "the new row is a branch, whose target this check does not read"
    if why:
        return _ldgsts_unchecked(why, allow_hazard, out)
    after = list(texts)
    after[idx] = sass
    after_targets = {i: t for i, t in targets.items() if i != idx}
    return _ldgsts.gate(_ldgsts.new_findings((texts, targets), (after, after_targets),
                                             lambda i: i, rule_arch),
                        allow_hazard=allow_hazard, out=out)


def _ldgsts_unchecked(why, allow_hazard, out):
    if allow_hazard is True:
        return ["WARNING: written as given, the LDGSTS fill rule NOT checked: " + why]
    raise ValueError("the LDGSTS fill check could not run (%s); nothing written%s; "
                     "%s writes it anyway" % (why, " to %s" % out if out else "", ALLOW_HAZARD))


def cmd_text(a):
    return edit_text(a.cubin, a.idx, a.sass, a.out, kernel=a.kernel, arch=a.arch,
                     stall=a.stall, auto_stall=a.auto_stall,
                     stall_mode=a.stall_mode, allow_hazard=a.allow_hazard, force_words=a.force_words)


def cmd_asm(a):
    """Assemble one SASS line: hex and control on stdout, the raw 16 bytes to -o. --arch resolves like
    `lookup`'s."""
    arch = _no_cubin_arch(a.arch)
    if a.force_words:
        from kerneltools.sassedit import force_words as experiment
        body = _cubin.assemble(a.sass, arch=arch, oracle_verify=False)
        enc = _cubin.encode_control(body, stall=a.stall, yield_=a.yield_, wr_barrier=a.wr_barrier,
                                    rd_barrier=a.rd_barrier, wait_mask=a.wait_mask, reuse=a.reuse)
        _session.emit(experiment.WARNING, file=sys.stderr)
        _session.emit(f"Use --word 0x{int.from_bytes(enc, 'little'):032x} with control --force-words.",
                      file=sys.stderr)
    else:
        enc = _cubin.assemble(a.sass, arch=arch,
                              stall=1 if a.stall is None else a.stall,
                              yield_=a.yield_ or 0,
                              wr_barrier=7 if a.wr_barrier is None else a.wr_barrier,
                              rd_barrier=7 if a.rd_barrier is None else a.rd_barrier,
                              wait_mask=a.wait_mask or 0, reuse=a.reuse)
    _session.emit("%s  // %s" % (enc.hex(), _cubin.control_str(enc, reuse=True)))
    if a.out:
        with open(a.out, "wb") as f:
            f.write(enc)


def _run_workflow(argv, unsafe_measured=None):
    """One workflow verb in-process (api.VerbResult); any failure raises ValueError with the step and its
    narration. ``unsafe_measured``: the grant of an edit that names a lowering (sched.unsafe_grant)."""
    from kerneltools.sassedit import api as _api
    from rsi_core import spans as _spans
    with _spans.span("sassedit:" + str(argv[0])):
        return _api.run(list(argv), unsafe_measured=unsafe_measured).check()


def _cut(name, width=160):
    return name if len(name) <= width else name[:width - 1] + "…"


def _kernel_names(names, limit=24):
    """The cubin's kernel names for a refusal: a cubin of many long DSL names stays a short message."""
    shown = [_cut(n) for n in names[:limit]]
    return ", ".join(shown) + (", and %d more" % (len(names) - limit) if len(names) > limit else "")


def _kernel_index(names, kernel):
    """Select the same kernel from the cubin's names or its dumped workspace."""
    if kernel is None:
        if len(names) != 1:
            raise ValueError("cubin has %d kernels (%s): name the one to edit as kernel"
                             % (len(names), _kernel_names(names)))
        return 0
    try:
        return names.index(kernel)
    except ValueError:
        raise ValueError("kernel %r not found — cubin has: %s"
                         % (_cut(kernel), _kernel_names(names))) from None


def _resize_pick_kernel(dumpdir, kernel):
    with open(os.path.join(dumpdir, "qrc_workspace.json")) as f:
        rows = json.load(f)["kernels"]
    return rows[_kernel_index([r["kernel"] for r in rows], kernel)]


def add_sched(p, *, reschedule=False):
    """List the scheduling presets this edit can label."""
    from kerneltools.sassedit import sched as _sched_mod
    modes = _sched_mod.RESCHEDULE_MODES if reschedule else _sched_mod.ENGINE_MODES
    low = " or ".join(m for m in _sched_mod.BELOW_CONTRACT_MODES if m in modes)
    p.add_argument("--sched", dest="sched", default=None, metavar="PRESET",
                   type=_kbox_sass_cli.sched_spelling(where="--sched"),
                   help=f"Choose from {', '.join(modes)}. Old names work. The default comes from "
                        f"KG_SCHED_DEFAULT, then nvidia_mimicry. A lowering ({low}) can go below "
                        "NVIDIA's spacing and carries the below_contract label."
                        + (" Hardware needs the whole kernel." if reschedule else ""))


def add_force_words(p):
    p.add_argument("--force-words", action="store_true",
                   help="experiment with exact instruction bits in existing slots. Keep the "
                        "requested controls even if a check objects. Report findings and write "
                        "an UNVERIFIED cubin that may hang or compute wrong results. In text, "
                        "RAW=0x followed by 32 hex digits supplies a whole word")


def add_allow_hazard(p):
    """The opt-out of :func:`hazard_gate`, one spelling for every verb."""
    p.add_argument("--allow-hazard", dest="allow_hazard", action="store_true",
                   help="write even when the scheduler of record finds a dependency the edit's "
                        "control words leave short or uncovered, or its walk of the words' own "
                        "scoreboard waits stops at its visit cap (X3 cfg-truncated: an "
                        "incomplete check, written UNCHECKED, hazards_unchecked in a result); "
                        "the findings are printed (default: refuse, nothing written)")


def add_edit_args(p, *, text=False, control=False, hazard=False):
    """The edit flags: `control`'s fields, `text`'s assembly flags, or both (`ab`'s sugar); ``hazard``
    adds --allow-hazard."""
    if hazard:
        add_allow_hazard(p)
    p.add_argument("--stall", type=int, default=None,
                   help="stall cycles before the next instr issues (0-15)")
    if control:
        p.add_argument("--yield", dest="yield_", type=int, default=None,
                       help="RAW yield bit 109 (0/1): 1 = keep issuing, 0 = the warp may yield "
                            "(the span's Y; stall 0 and 12-15 need 0)")
        p.add_argument("--wr-barrier", dest="wr_barrier", type=int, default=None,
                       help="write-barrier index this instr SETS (0-7; 7=none) for its "
                            "variable-latency result")
        p.add_argument("--rd-barrier", dest="rd_barrier", type=int, default=None,
                       help="read-barrier index this instr SETS (0-7; 7=none) for variable-latency "
                            "operand reads")
        p.add_argument("--wait-mask", dest="wait_mask", type=int, default=None,
                       help="6-bit wait mask (0-63): WAIT on these scoreboard barriers before issuing")
        p.add_argument("--reuse", type=int, default=None,
                       help="4-bit operand reuse-cache mask (0-15): reuse prior-instr source regs "
                            "(saves read ports)")
    if text:
        p.add_argument("--arch", default=None,
                       help="arch for SASS assembly / auto-stall (default: the cubin's "
                            "own (ELF) arch; another one is refused)")
        p.add_argument("--auto-stall", dest="auto_stall", action="store_true",
                       help="set a measured arch-correct stall (default: latency-safe — correct even if "
                            "the next instruction reads this result; a variable-latency producer, or an "
                            "op with no measured latency, gets its issue interval and says so)")
        p.add_argument("--stall-mode", dest="stall_mode", choices=("safe", "throughput"), default="safe",
                       help="safe=measured dependent latency (default); throughput=independent-ILP interval")


# the verbs this module adds to `kbox sass`, in help order
EDIT_COMMANDS = ("info", "disasm", "analyze", "diff", "cost", "lookup", "control", "text",
                 "asm", "insert", "delete", "text-edit", "reschedule", "ab")

_OWN_ARCH = "default: the cubin's own (ELF) arch; another one is refused"
_NO_CUBIN_ARCH = ("default: the selected KernelBox MCP boundary's GPU, else this machine's GPU, else the "
                  "default boundary's GPU; announced on stderr")
_ONLY_KERNEL = "kernel name (default: the only kernel)"
_VSASS_PRESSURE = ("strict", "grow", "fail", "rename")


def _verb(sub, name, fn, help, *positionals, kernel=False, arch=None, json=False):
    """One verb's parser: its positionals (a name, or (name, add_argument keywords)), then --kernel
    (True, or its help), --arch (its help) and --json."""
    s = sub.add_parser(name, help=help)
    s.set_defaults(fn=fn)
    for arg in positionals:
        arg_name, kw = (arg, {}) if isinstance(arg, str) else arg
        s.add_argument(arg_name, **kw)
    if kernel:
        s.add_argument("--kernel", default=None, help=None if kernel is True else kernel)
    if arch is not None:
        s.add_argument("--arch", default=None, help=arch)
    if json:
        s.add_argument("--json", action="store_true", help="emit machine-readable JSON (for LLMs/scripts)")
    return s


def _out(s, required=True, help="output cubin path"):
    s.add_argument("-o", "--out", required=required, default=None, help=help)


def add_commands(sub) -> None:
    """Register this module's verbs on `kbox sass`'s subparsers; cli.main dispatches them with
    run_command."""
    idx = ("idx", {"type": int, "help": "0-based instruction index (from `disasm`)"})
    _verb(sub, "info", cmd_info, "list a cubin's kernels and their instruction counts", "cubin")
    s = _verb(sub, "disasm", cmd_disasm, "disassemble a cubin with the control bits nvdisasm hides "
              "(stall, yield, scoreboards, reuse)", "cubin", kernel=True)
    s.add_argument("--no-live", action="store_true",
                   help="skip the live=<n> column (nvdisasm -plr's occupied-register count, a second pass)")
    _verb(sub, "analyze", cmd_analyze, "per-instruction pipe, stall, latency-safe stall and unsafe "
          "dependencies", "cubin", kernel=True, arch=_OWN_ARCH, json=True)
    _verb(sub, "diff", cmd_diff, "per-instruction differences between two cubins (verify an edit)",
          "cubin_a", "cubin_b", kernel=True, json=True,
          arch="arch for the dual-issue .reuse-drop throughput warning (%s)" % _OWN_ARCH)
    _verb(sub, "cost", cmd_cost, "static cost: cycles per issue port, the bottleneck, cycles per "
          "iteration", "cubin", kernel=True, arch=_OWN_ARCH, json=True)
    _verb(sub, "lookup", cmd_lookup, "an opcode's measured pipe, throughput stall and latency (no cubin)",
          ("sass", {"help": "opcode or SASS text, e.g. 'IMAD' or 'FFMA R4, R5, R6, R7'"}),
          arch="arch whose tables answer (%s)" % _NO_CUBIN_ARCH, json=True)
    s = _verb(sub, "control", cmd_control, "edit one instruction's control fields -> patched cubin",
              "cubin", idx, kernel="kernel name (default: the only/first kernel)")
    add_edit_args(s, control=True, hazard=True)
    add_force_words(s)
    s.add_argument("--word", help="with --force-words, replace the entire instruction by an "
                   "integer written as 0x and 32 hex digits, most significant digit first")
    _out(s)
    s = _verb(sub, "text", cmd_text, "replace one instruction by SASS text, re-assembled -> patched "
              "cubin; a hazard the scheduler of record finds refuses (--allow-hazard writes it)",
              "cubin", ("idx", {"type": int}), "sass", kernel=True)
    add_edit_args(s, text=True, hazard=True)
    add_force_words(s)
    _out(s, help=None)
    s = _verb(sub, "asm", cmd_asm, "assemble one SASS line -> its 16-byte encoding (hex on stdout)",
              ("sass", {"help": "SASS text, e.g. 'FFMA R4, R5, R6, R7 ;'"}),
              arch="arch for assembly (%s)" % _NO_CUBIN_ARCH)
    add_edit_args(s, control=True)
    s.add_argument("--force-words", action="store_true",
                   help="assemble the instruction and set controls as given, even if a checker objects. "
                        "This unverified word may hang or compute wrong results")
    _out(s, required=False, help="also write the raw 16-byte encoding here")
    s = _verb(sub, "insert", cmd_insert, "insert SASS lines before instruction IDX: branches retargeted, "
              "new control words from sass_sched (--stall/--wait-mask/--wr-barrier/--rd-barrier pin "
              "them) -> verified cubin",
              "cubin", ("idx", {"type": int, "help": "0-based index to insert before (from `disasm`; "
                                "the instruction count appends)"}), kernel=_ONLY_KERNEL)
    s.add_argument("--sass", action="append", required=True,
                   help="SASS text to insert (repeatable, inserted in order)")
    s.add_argument("--expect", default=None, help="refuse unless the instruction at IDX contains this text")
    add_edit_args(s, control=True, hazard=True)
    add_sched(s)
    _out(s)
    s = _verb(sub, "delete", cmd_delete, "delete instruction IDX: branches retargeted -> verified cubin",
              "cubin", idx, kernel=_ONLY_KERNEL)
    s.add_argument("--expect", default=None, help="refuse unless the instruction at IDX contains this text")
    s.add_argument("--reclaim-stall", dest="reclaim_stall", action="store_true",
                   help="keep the surviving control words exactly, dropping the deleted row's stall "
                        "(unsafe: spacing across the seam can fall below a latency floor; by default "
                        "the predecessor absorbs it)")
    add_allow_hazard(s)
    _out(s)
    s = _verb(sub, "text-edit", _textedit.cmd_textedit, "edit a whole kernel's SASS as text: dump it, "
              "change, add or delete lines (virtual registers such as V0, D0, UV0 and VP0 get "
              "physical ones), reassemble (branches retargeted, new rows scheduled by sass_sched) -> "
              "oracle-gated cubin", "cubin", kernel=_ONLY_KERNEL)
    s.add_argument("--function", default=None,
                   help="one function inside a linked kernel (a persistent megakernel's component, by its "
                        "symbol): --dump-only prints its rows, and an edit of them applies in place, every "
                        "other byte kept (linked_edit.py)")
    src = s.add_mutually_exclusive_group()
    src.add_argument("--from-file", dest="from_file", default=None,
                     help="read the edited SASS text from this file (skip $EDITOR)")
    src.add_argument("--from-stdin", dest="from_stdin", action="store_true",
                     help="read the edited SASS text from stdin (skip $EDITOR)")
    src.add_argument("--dump-only", dest="dump_only", action="store_true",
                     help="print the kernel's editable SASS text (stdout or --text-out) and exit")
    s.add_argument("--text-out", dest="text_out", default=None,
                   help="with --dump-only, write the editable text here instead of stdout")
    _out(s, required=False, help="output cubin path (required unless --dump-only)")
    s.add_argument("--ctrl", action="store_true",
                   help="dump every row with its control span ({S<stall> [Y] W<sb|-> R<sb|-> B<sb,..|->}); "
                        "the span is stripped on the way back, so an unedited dump round-trips")
    s.add_argument("--ctrl-mode", dest="ctrl_mode", choices=_textedit.CTRL_MODES, default="auto",
                   help="what the spans mean on apply: auto = ignored (default; the scheduler fills "
                        "changed and new rows), pins = a changed or !-marked span pins its row, manual = "
                        "every row pinned as written (no scheduling)")
    s.add_argument("--allow-fence-reorder", dest="allow_fence_reorder", action="store_true",
                   help="ship a reorder that moves a compiler row across a fence (sass_sched.fast."
                        "row_fences); refused by default, and the output says 'fence-reorder-allowed:'")
    s.add_argument("--check", action="store_true",
                   help="write nothing: stderr line 1 is 'refused: <finding and fix>' (exit 1) or 'ok' "
                        "(exit 0; exit 2 = the check could not run), then the scheduler of record's "
                        "per-row verdicts as JSON")
    add_allow_hazard(s)
    add_force_words(s)
    add_sched(s)
    s.add_argument("--vsass-pressure", dest="vsass_pressure", choices=_VSASS_PRESSURE, default=None,
                   help="virtual registers (V0, D0, Q0, UV0, VP0, ...) with no free register: strict "
                        "(default) refuses and never moves existing code, grow raises the register "
                        "count, fail refuses naming the shortfall, rename moves an existing register "
                        "to make room and lists every changed row")
    s.add_argument("--no-vsass-precise", dest="no_vsass_precise", action="store_true",
                   help="place virtual registers only in registers the kernel never uses (no "
                        "liveness holes)")
    s.add_argument("--vsass-dry-run", dest="vsass_dry_run", action="store_true",
                   help="print the SASS with virtual registers replaced (stdout or --text-out) and "
                        "the allocation, and write nothing")
    s.add_argument("--vsass-report", dest="vsass_report", default=None,
                   help="write the virtual-register allocation (or its refusal) as JSON here")
    s = _verb(sub, "reschedule", _textedit.cmd_reschedule, "rename and reschedule a straight-line region "
              "by the measured tables -> patched cubin (always validate outputs on hardware)",
              "cubin", kernel=_ONLY_KERNEL, arch=_OWN_ARCH)
    # one --no-<name> per optimizer switch, from the table the page and the MCP read too
    from rsi_core.optimize_features import FEATURES as _OPT_FEATURES
    for feat in _OPT_FEATURES:
        s.add_argument("--no-" + feat.name, dest="no_" + feat.name, action="store_true",
                       help="switch off: " + feat.help)
    s.add_argument("--regcount", type=int, default=None,
                   help="register budget: the declared count a rename may raise the kernel to (usable "
                        "ceiling is N-3; default: the most that keeps the kernel's warps per SM)")
    s.add_argument("--max-threads", dest="max_threads", type=int, default=None,
                   help="largest blockDim the kernel launches with: caps regcount at 65536//threads")
    s.add_argument("--force", action="store_true",
                   help="apply even when the model makespan does not beat the original")
    s.add_argument("--region", default=None,
                   help="lo:hi inclusive instruction indices (default: every schedulable run of the "
                        "kernel)")
    s.add_argument("--json", action="store_true")
    add_sched(s, reschedule=True)
    _out(s, help=None)
    _lent_verb(sub, "ab", AB_HELP, AB_REFUSAL)


# `ab` runs on a GPU and lives in KernelBox (kernelbox/sass_ab.py), which lends it through
# kerneltools.sass_verbs; the verb keeps its place and help here either way
AB_HELP = ("guarded A/B benchmark of a baseline and a patched cubin on one session: gate both, "
           "compare every output byte-exact, then interleaved GPU timing (no timings on a mismatch)")
AB_REFUSAL = "the ab verb runs on a GPU and lives in KernelBox: run kbox sass ab"


def _lent_verb(sub, name, help, refusal):
    """A verb another package lends `kbox sass` (kerneltools.sass_verbs): its own arguments and code
    when one registered it, else a parser that takes any words after the verb and refuses with
    ``refusal`` (exit 2, could not run)."""
    if name not in _sass_verbs.LENT_VERBS:
        # the pool routes plans by that table, so a verb missing from it would reach a worker that
        # lacks it
        raise RuntimeError(f"internal command table mismatch: {name} is lent but not in "
                           f"sass_verbs.LENT_VERBS")
    load = _sass_verbs.VERBS.get(name)
    if load is not None:
        add_args, run = load()
        add_args(_verb(sub, name, run, help))
        return

    def refuse(_args):
        raise ValueError(refusal)
    # No word starts with NUL, so every word is a positional: the refusal is the answer however the
    # verb was spelled (--help included).
    s = sub.add_parser(name, help=help, add_help=False, prefix_chars="\0")
    s.add_argument("words", nargs=argparse.REMAINDER)
    s.set_defaults(fn=refuse)


def run_command(args) -> int:
    """Run one of this module's verbs (parsed by `kbox sass`)."""
    try:
        rc = args.fn(args)
    except (ValueError, OSError) as e:  # a bad --arch, stall or file: a message, not a traceback
        _session.note_error(e)
        _session.emit("error: %s" % e, file=sys.stderr)
        check = getattr(args, "check", False)
        if (getattr(args, "force_words", None) is False and not getattr(args, "function", None)
                and _trial_refusal(e, check=check)):
            offer_force_words(check=check)
        # exit codes (AGENT_LOOP §13): 1 = the hazard gate refused the edit as written, 2 = could not run
        return 1 if getattr(e, "kind", None) == "hazard" else 2
    return rc if isinstance(rc, int) else 0


def main(argv=None):
    """`kbox sass`. The cli is bound at import (bottom), so a verb runs the functions a caller patched
    here."""
    return _kbox_sass_cli.main(list(sys.argv[1:] if argv is None else argv))


# imported last: import cycles are harmless
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import analyze as _analyze  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import sched_check as _sched_check  # noqa: E402
from kerneltools.sassedit import textedit as _textedit  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import cli as _kbox_sass_cli  # noqa: E402
from kerneltools.sassedit import ldgsts_guard as _ldgsts  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import edit_gate as _gate  # noqa: E402
from kerneltools.sassedit.edit_gate import (  # noqa: E402
    ALLOW_HAZARD, hazard_gate, shipped_walk_gate)
from kerneltools.sassedit.resize import cmd_delete, cmd_insert, print_regcount_raised  # noqa: E402
from kerneltools.sassedit import hidden_desc as _hidden_desc  # noqa: E402
from kerneltools.sassedit import reuse_cache as _reuse  # noqa: E402
