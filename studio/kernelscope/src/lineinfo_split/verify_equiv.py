"""The proof that two cubins hold the same machine code: :func:`verify_equivalence` compiles the
original and the split through one proof link and compares their instructions, encodings and
sections, and :func:`granularity` counts, per function, the instructions on each source line of the
two. verify.py re-exports every name here, and keeps the shared memo of parsed disassembly
(``_RECORDS``) that :func:`parsed_records` reads.

Tests patch some of these names on verify.py, so the code here reads each name a test patches
(``compile_linked_pair``, ``make_modid_witness``, ``parsed_records``, ``point_proof_link``,
``verify_equivalence``, ``_join_records``, ``_prove_nondet_diffs``, ``_read_sections``), and the memo
it takes from
verify.py (``_RECORDS_CACHE``, which would otherwise be a circular import), through :func:`_vf` when
it runs.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rsi_core import nvdisasm as _nvd

from . import nvtools, product_cache, stages, toolbox
from .proof_link import _check_cancel, mint_proof_link, release_proof_link
from .verify_modid import _diff_section_maps, _section_is_pathy


def _vf():
    """verify.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import verify
    return verify


@dataclass
class FuncEquiv:
    func: str
    orig_count: int
    split_count: int
    identical: bool                # text AND 128-bit encodings identical
    first_diff: Optional[Tuple[int, str, str]] = None  # (idx, orig, split) TEXT
    # text matches but a 128-bit encoding differs (a moved branch target, control bits)
    first_encoding_diff: Optional[Tuple[int, str, str]] = None


@dataclass
class EquivReport:
    arch: str
    identical: bool
    functions: List[FuncEquiv] = field(default_factory=list)
    orig_error: Optional[str] = None
    split_error: Optional[str] = None
    encodings_identical: Optional[bool] = None
    sections_identical: Optional[bool] = None
    # non-allowlisted sections that differ only in nvcc's module-id (_prove_nondet_diffs)
    nondet_metadata_diffs: List[str] = field(default_factory=list)
    # "modid-hash" (deterministic TU-identity hash), "self-witness" (per-invocation wobble)
    nondet_proof: str = ""
    # non-allowlisted diffs not proven path-derived (identical=False then)
    section_diffs: List[dict] = field(default_factory=list)
    # kernel-scoped verification: the mangled symbols compared. ``identical=True`` then
    # claims only their text, encodings and per-kernel sections; the rest is unverified.
    scope: Optional[List[str]] = None
    notes: List[str] = field(default_factory=list)
    # the split tree was the original's bytes, so its cubin is a copy of the original's and no
    # compile was compared (compile_linked_pair's same_tree)
    same_tree: bool = False

    def summary(self) -> str:
        if self.orig_error or self.split_error:
            orig = "FAILED" if self.orig_error else "ok"
            split = "FAILED" if self.split_error else "ok"
            return f"compile error (orig: {orig}, split: {split})"
        tag = "IDENTICAL" if self.identical else "DIFFERS"
        parts = [f"{f.func}: {f.orig_count}->{f.split_count} "
                 f"{'==' if f.identical else '!='}" for f in self.functions]
        s = f"SASS {tag} [{self.arch}] | " + " | ".join(parts)
        if self.nondet_metadata_diffs:
            s += (" | module-id metadata diffs (proven, "
                  + (self.nondet_proof or "?") + "): "
                  + ",".join(self.nondet_metadata_diffs))
        if self.section_diffs:
            s += (" | SECTION DIFFS: " + ",".join(d["section"] for d in self.section_diffs))
        return s


def _seq(insns) -> List[Tuple[str, Optional[int]]]:
    # label records carry no machine code, so one labels-included parse serves both views
    return [(i.sass, i.ic) for i in insns if i.label is None]


def parsed_records(path: str, *, encodings: bool = True, from_inline: bool = False) -> list:
    """``nvtools.disasm(path, include_labels=True, encodings=..., from_inline=...)``,
    content-keyed and shared.  Callers must treat the rows as frozen. ``from_inline`` is for a
    caller that runs the -gi pass of the same cubin anyway (nvtools.nvdisasm_raw); the rows are
    the same either way."""
    return _vf()._RECORDS_CACHE.get(
        path,
        lambda sha: (sha, encodings),
        lambda p: nvtools.disasm(p, include_labels=True, encodings=encodings,
                                 from_inline=from_inline),
        join_fn=lambda fut: _vf()._join_records(fut),
    )


def _op_stopped() -> bool:
    """Has this thread's op stopped: its budget spent or its nvdisasm cancel event set?"""
    return nvtools._op_stopped()


def _join_records(fut):
    """The rows of another caller's parse in flight, or None when they are no answer."""
    return nvtools._join_flight(fut)


def _stop_if_stopped() -> None:
    """Raise BudgetExpired or Cancelled once this thread's op has stopped."""
    nvtools._stop_if_stopped()


def _runs_inline(also: Optional[Dict[str, list]], side: str) -> bool:
    """Does the wave's ``also`` run a -gi pass on that side's cubin? Its -g records then come from
    that listing (nvtools.plain_of_inline) instead of a run of their own."""
    return any(tuple(fl)[:1] == ("-gi",) for fl in (also or {}).get(side) or ())


def _wave_jobs(also: Optional[Dict[str, list]], oc: str, sc: str, twins: bool,
               split_rendered: bool = False) -> list:
    """The (cubin, flags) passes of ``also`` that the build still needs once the wave knows
    whether its cubins are twins (nvtools.declare_twins). Twins skip the original's listings,
    which are rendered from the split's -gi listing, and the split's liveness pass, which is the
    original's. When the door already holds the original's -gi listing (``split_rendered``,
    nvtools.renders_split), the split's listings are rendered from it, so they are skipped too.
    Other pairs skip the original's liveness pass, which stands in only for a twin's."""
    jobs = []
    for side, fls in (also or {}).items():
        for fl in map(tuple, fls):
            live = fl == nvtools.PLR_FLAGS
            if (side == "orig" and live != twins) or (side == "split" and live and twins):
                continue
            if side == "split" and split_rendered and not live:
                continue
            jobs.append((oc if side == "orig" else sc, fl))
    return jobs


def _text_rows(sections: Dict[str, tuple]) -> Dict[str, int]:
    """{function: instruction rows} from a cubin's _read_sections map: a .text.<function>
    section holds one 16-byte instruction word per row, in nvdisasm's order."""
    return {name[len(".text."):]: sec[2] // 16 for name, sec in sections.items()
            if name.startswith(".text.") and sec[2]}


def _warm_original_side(oc: str, also: Optional[Dict[str, list]]) -> Optional[threading.Thread]:
    """Disassemble the compiled original in the background while the split side compiles. The
    proof's wave then finds its records parsed (parsed_records joins an in-flight parse of the
    same content) and the view's passes in the door's store; on the llama1b megakernel that wait
    was 2-3 s after the split compile. A failure here is the wave's to report, so it is dropped.
    -> the thread, which split_tree_verified joins when the store is one kernel's, or None."""
    if os.environ.get("KSCOPE_RECORDS_MEMO", "1") == "0" or not os.path.isfile(oc):
        return None

    orig = [tuple(fl) for fl in (also or {}).get("orig") or ()]
    # the original's liveness pass only stands in for a twin split's (nvtools.declare_twins)
    views = [fl for fl in orig if fl != nvtools.PLR_FLAGS]

    def run():
        if len(views) < len(orig) and nvtools.may_have_twin(oc):
            # A likely twin's split borrows the original's liveness pass and renders its -gi -hex
            # listing from the original's (nvtools.renders_split), so both of the original's passes
            # run now, beside each other while the split compiles, and the split's view runs none
            # after its compile (docs/perf/EDIT_LOOP.md, section 12).
            gi = threading.Thread(target=toolbox.carry_op(nvtools.warm_original_listing), args=(oc,),
                                  daemon=True, name="lis-warm-original-gi")
            try:
                gi.start()
            except RuntimeError:            # no thread to be had: the split runs its own pass
                gi = None
            nvtools.warm_disasm(oc, nvtools.PLR_FLAGS)
            if gi is not None:
                gi.join()
            return
        # The view's passes run beside the records' pass, not after it and its parse: in series the
        # -gi pass started only once the split compile ended, and the parts view waited for it. A
        # box with two nvdisasm slots or fewer keeps them in series, so this warm-up never holds
        # every slot while another build waits for one.
        passes, serial = [], list(views)
        if views and _nvd.slots() > 2:
            serial = []
            for fl in views:
                t = threading.Thread(target=toolbox.carry_op(nvtools.warm_disasm), args=(oc, fl), daemon=True,
                                     name="lis-warm-original-pass")
                try:
                    t.start()
                except RuntimeError:        # no thread to be had: run it after the records
                    serial.append(fl)
                else:
                    passes.append(t)
        with contextlib.suppress(Exception):
            _vf().parsed_records(oc, from_inline=_runs_inline(also, "orig"))
        for fl in serial:
            nvtools.warm_disasm(oc, fl)
        for t in passes:
            t.join()
        if views:
            # the parts view's -gi rows of the original, kept by nvtools.disasm's listing memo
            with contextlib.suppress(Exception):
                nvtools.disasm(oc, include_labels=True, inline_info=True)
    t = threading.Thread(target=toolbox.carry_op(run), name="lis-warm-original", daemon=True)
    t.start()
    return t


def _start_warm_up(pend, warm) -> None:
    """Run ``warm`` now, or once the pending original's compile ends. Either way it runs in this op's
    context (its budget, its kernel's store, its nvdisasm line and cancel event), taken here in the
    op's thread: the future's callback runs on the compile's pool thread after the compile's own copy
    of that context has exited, so a warm-up that took its context there saw no deadline, no cancel
    event and no kernel store, and wrote the box-wide store."""
    if pend is None:
        warm()
    else:
        pend.when_done(toolbox.carry_op(warm))


def verify_equivalence(orig_cu: str, split_cu: str, arch: str = "sm_89",
                       opt: str = "-O3", workdir: Optional[str] = None,
                       extra: Optional[List[str]] = None,
                       extra_split: Optional[List[str]] = None,
                       reuse_orig: bool = False,
                       prefetch_also: Optional[Dict[str, list]] = None,
                       cancel=None,
                       only_kernels: Optional[List[str]] = None,
                       expect_witness: bool = False,
                       split_result=None,
                       pre_witness=None,
                       on_pair_ready=None,
                       modid_witness=None) -> EquivReport:
    """Compare instruction text, 128-bit encodings and machine sections of both builds; kernel
    scope limits the claim rather than hiding other differences. ``extra`` and ``extra_split`` go
    on the command lines as given: a caller splits a person's comma lists of folders where those
    flags enter (nvtools.split_search_lists, as verify_tree and variants do), since they also hold
    the caller's own include folders, each of which must stay one argument."""
    if not workdir:
        # this call's own workspace: nothing in the report points into it
        own = tempfile.mkdtemp(prefix="lis_verify_")
        try:
            return _vf().verify_equivalence(
                orig_cu, split_cu, arch=arch, opt=opt, workdir=own,
                extra=extra, extra_split=extra_split, reuse_orig=reuse_orig,
                prefetch_also=prefetch_also, cancel=cancel,
                only_kernels=only_kernels, expect_witness=expect_witness,
                split_result=split_result, pre_witness=pre_witness,
                on_pair_ready=on_pair_ready, modid_witness=modid_witness)
        finally:
            shutil.rmtree(own, ignore_errors=True)
    tmp = workdir
    os.makedirs(tmp, exist_ok=True)
    oc = os.path.join(tmp, "orig.cubin")
    sc = os.path.join(tmp, "split.cubin")
    split_extra = extra if extra_split is None else extra_split
    rep = EquivReport(arch=arch, identical=False)
    # Two source spellings are not an identity proof: stage both trees behind one same-argv link.
    if split_result is None and split_extra == extra \
            and os.path.abspath(orig_cu) != os.path.abspath(split_cu):
        staged = _stage_proof_pair(orig_cu, split_cu, tmp, extra, rep)
        if staged is not None:
            link, oroot, sroot, base, base_extra = staged
            try:
                spell, spell_extra, r1, r2 = _vf().compile_linked_pair(
                    link, oroot, sroot, base, arch=arch, opt=opt,
                    base_extra=base_extra, oc=oc, sc=sc, cancel=cancel)
                if r1 is not None and r1.returncode != 0:
                    rep.orig_error = nvtools.clip_stderr(r1.stderr, 2000, 800)
                    return rep
                # one more hop in the link form: split_result stops it staging again
                return _vf().verify_equivalence(
                    spell, spell, arch=arch, opt=opt, workdir=tmp,
                    extra=spell_extra, extra_split=spell_extra,
                    reuse_orig=True, prefetch_also=prefetch_also,
                    cancel=cancel, only_kernels=only_kernels,
                    expect_witness=expect_witness, split_result=r2,
                    pre_witness=lambda: _vf().point_proof_link(link, oroot),
                    on_pair_ready=on_pair_ready,
                    modid_witness=_vf().make_modid_witness(
                        link, sroot, base, spell, spell_extra, arch, opt,
                        tmp))
            finally:
                release_proof_link(link)
    return _verify_equivalence_inner(orig_cu, split_cu, arch, opt, tmp, oc,
                                     sc, extra, split_extra, reuse_orig,
                                     rep, prefetch_also,
                                     cancel,
                                     only_kernels, expect_witness,
                                     split_result, pre_witness,
                                     on_pair_ready, modid_witness)


def _stage_proof_pair(orig_cu: str, split_cu: str, tmp: str,
                      extra: Optional[List[str]], rep: "EquivReport"):
    """Put a two-path identity pair ON the proof link, or None."""
    base = os.path.basename(orig_cu)
    if not base:
        return None
    proof = os.path.join(tmp, "proofpair")
    oroot, sroot = os.path.join(proof, "orig"), os.path.join(proof, "split")
    link = None
    try:
        os.makedirs(oroot, exist_ok=True)
        os.makedirs(sroot, exist_ok=True)
        shutil.copyfile(orig_cu, os.path.join(oroot, base))
        shutil.copyfile(split_cu, os.path.join(sroot, base))
        link = mint_proof_link(tmp)
    except OSError as e:
        if link is not None:
            release_proof_link(link)
        rep.notes.append(
            "the identity pair could not be staged under one spelling "
            "(%s: %s), so each side compiles under its own path. nvcc's "
            "module id is path-derived, so a .strtab/.symtab difference in "
            "this report may be that and not a divergence"
            % (type(e).__name__, e))
        return None
    odir = os.path.dirname(os.path.abspath(orig_cu))
    return link, oroot, sroot, base, list(extra or []) + ["-I", odir]


def _sec_in_scope(name: str, syms) -> bool:
    """Does ELF section ``name`` belong to one of the scoped kernels?"""
    base = name.split("#")[0]
    return any(base.endswith("." + s) for s in syms)


def _fast_trial_identical(osec: dict, tsec: dict, only_kernels=None) -> bool:
    """A fast trial's verdict from the original's and the trial's ``_read_sections`` maps. The
    trial compiles from another directory than the proof link, so a section that carries the path
    may differ, on Blackwell in its ``.nv.merc.`` twin as well."""
    diffs = _diff_section_maps(osec, tsec)
    if only_kernels:
        # scoped like the full verify: an out-of-scope diff is no DROP
        sset = set(only_kernels)
        diffs = [d for d in diffs if _sec_in_scope(d["section"], sset)]
    return all(d["may_differ"] or _section_is_pathy(d["section"]) for d in diffs)


def _verify_equivalence_inner(orig_cu, split_cu, arch, opt, tmp, oc, sc,
                              extra, split_extra, reuse_orig,
                              rep, prefetch_also=None,
                              cancel=None,
                              only_kernels=None,
                              expect_witness=False,
                              split_result=None,
                              pre_witness=None,
                              on_pair_ready=None,
                              modid_witness=None) -> EquivReport:
    """The body of :func:`verify_equivalence` (see its docstring) — split out
    only so the memo scope is a single ``with`` at the entry point."""
    # reuse_orig: the caller guarantees oc is current for this run
    import concurrent.futures as _cf
    _need_orig = not (reuse_orig and os.path.isfile(oc))

    def _original_side():
        return nvtools.compile_cubin(orig_cu, oc, arch=arch, opt=opt,
                                     extra=extra, cancel=cancel)
    if split_result is not None:
        r2 = split_result
        r1 = _original_side() if _need_orig else None
    else:
        with _cf.ThreadPoolExecutor(max_workers=1) as _ex:
            f1 = _ex.submit(_original_side) if _need_orig else None
            r2 = nvtools.compile_cubin(split_cu, sc, arch=arch, opt=opt,
                                       extra=split_extra, cancel=cancel)
            r1 = f1.result() if f1 is not None else None
    # a cancelled compile comes back rc=-9: unwind, never report it as a compile error
    _check_cancel(cancel, "the verify compile pair")
    if r1 is not None and r1.returncode != 0:
        rep.orig_error = nvtools.clip_stderr(r1.stderr, 2000, 800)
        return rep
    if r2.returncode != 0:
        rep.split_error = nvtools.clip_stderr(r2.stderr, 2000, 800)
        return rep
    # A speculative self-witness is advisory; join/discard it when the real proof does not need it.
    wit_fut = None
    spec_ex = None
    if expect_witness and only_kernels is None:
        _launch_wit = True
        if pre_witness is not None:
            try:
                pre_witness()
            except Exception:
                # fail closed: the link may still point at the split tree, so no
                # speculative witness; the late path re-runs pre_witness
                _launch_wit = False
        if _launch_wit:
            spec_ex = _cf.ThreadPoolExecutor(max_workers=1)
            wit_fut = spec_ex.submit(
                product_cache.carry(nvtools.compile_cubin), orig_cu,
                os.path.join(tmp, "selfwitness.cubin"),
                arch=arch, opt=opt, extra=extra, cancel=cancel)
    try:
        # A pair with the same code (every non-debug section byte-identical) has identical
        # instructions, so its proof reads only the section maps and runs no nvdisasm, at any
        # size (a megakernel's pair is 7 MB). Only declared twins, within 1 MiB, also have one
        # side's view listings rendered from the other's -gi listing.
        twins, judged = nvtools.code_twins(oc, sc)
        same = bool(judged)
        # the proof's four reads (two disassemblies, two section maps) run as one wave:
        # nvdisasm costs ~0.23 s of start-up each
        with nvtools.provisional_twin_listings():     # only asks whether the split renders
            _also = _wave_jobs(prefetch_also, oc, sc, twins, twins and nvtools.renders_split(oc))
        with stages.span(stages.DISASM):
            # the disassemblies run under the op's budget and cancel (toolbox.carry_op, one per task)
            with toolbox.op_cancel(cancel), _cf.ThreadPoolExecutor(max_workers=4 + len(_also)) as _ex:
                for _job in _also:
                    _ex.submit(toolbox.carry_op(nvtools.warm_disasm), *_job)
                if not same:
                    f_obf = _ex.submit(toolbox.carry_op(_vf().parsed_records), oc,
                                       from_inline=_runs_inline(prefetch_also, "orig"))
                    f_sbf = _ex.submit(toolbox.carry_op(_vf().parsed_records), sc,
                                       from_inline=_runs_inline(prefetch_also, "split"))
                # a same-code pair's maps come from the very bytes code_twins judged
                f_osec = _ex.submit(product_cache.carry(_vf()._read_sections), judged[0] if same else oc)
                f_ssec = _ex.submit(product_cache.carry(_vf()._read_sections), judged[1] if same else sc)
                try:
                    obf = {} if same else nvtools.by_function(f_obf.result())
                    sbf = {} if same else nvtools.by_function(f_sbf.result())
                except Exception:
                    # a parse its cancel, or the thread's nvdisasm cancel event, stopped is the
                    # cancel, never an nvdisasm failure
                    _check_cancel(toolbox.op_cancelled, "the disassembly wave")
                    raise
                oc_sections = f_osec.result()
                sc_sections = f_ssec.result()
                _check_cancel(cancel, "the disassembly wave")
                if on_pair_ready is not None:
                    # early parts: the view is ready before the claim is decided; fired
                    # inside the wave so a first paint never waits for cache warming
                    try:
                        on_pair_ready()
                    except Exception:
                        pass
        _check_cancel(cancel, "the disassembly wave")
        twin_rows = _text_rows(sc_sections) if same else {}
        all_funcs = list(twin_rows) or list(dict.fromkeys(list(obf) + list(sbf)))
        overall = True
        n_insns = 0
        if only_kernels:
            scope = list(dict.fromkeys(only_kernels))
            rep.scope = scope
            rep.notes.append(
                "KERNEL-SCOPED verification: only " + ", ".join(scope)
                + " compared (instruction text + encodings + per-kernel ELF "
                "sections); every other kernel and the TU-global sections are "
                "UNVERIFIED")
            missing = [k for k in scope if k not in obf and k not in sbf and k not in twin_rows]
            if missing:
                overall = False
                rep.notes.append(
                    "scoped kernel(s) absent from BOTH cubins — a name that "
                    "matches nothing cannot verify anything: "
                    + ", ".join(missing))
            sset = set(scope)
            all_funcs = [f for f in all_funcs if f in sset]
            oc_sections = {k: v for k, v in oc_sections.items() if _sec_in_scope(k, sset)}
            sc_sections = {k: v for k, v in sc_sections.items() if _sec_in_scope(k, sset)}
        for fn in all_funcs:
            _check_cancel(cancel, "comparing %r" % fn)
            if same:
                n = twin_rows[fn]
                n_insns += 2 * n
                rep.functions.append(FuncEquiv(fn, n, n, True, None, None))
                continue
            oi = _seq(obf.get(fn, []))
            si = _seq(sbf.get(fn, []))
            n_insns += len(oi) + len(si)
            miss = sum(1 for _, ic in oi + si if ic is None)
            if miss:
                rep.notes.append(f"{fn}: {miss} row(s) missing the 128-bit "
                                 "encoding — text-only comparison there")
            ident = oi == si
            fd = fed = None
            if not ident:
                def _fmt(t):
                    return (f"{t[0]} [{t[1]:#034x}]" if t[1] is not None
                            else f"{t[0]} [ic=missing]")
                for k in range(min(len(oi), len(si))):
                    if oi[k] != si[k]:
                        if oi[k][0] == si[k][0]:   # same text, different encoding
                            fed = (k, _fmt(oi[k]), _fmt(si[k]))
                        else:
                            fd = (k, oi[k][0], si[k][0])
                        break
                if fd is None and fed is None:
                    fd = (min(len(oi), len(si)),
                          "<eof>" if len(oi) <= len(si) else oi[len(si)][0],
                          "<eof>" if len(si) <= len(oi) else si[len(oi)][0])
                if fed is not None:
                    texts_equal = [t for t, _ in oi] == [t for t, _ in si]
                    phrase = ("the WHOLE instruction text stream is identical"
                              if texts_equal else "the instruction text matches")
                    rep.notes.append(
                        f"{fn}: {phrase} but the machine-code ENCODINGS differ "
                        f"first at [{fed[0]}] — control bits or a moved branch "
                        "target the disassembly text does not render")
            overall = overall and ident
            rep.functions.append(FuncEquiv(fn, len(oi), len(si), ident, fd, fed))
        # nothing compared is unknown, not equal
        if not all_funcs or n_insns == 0:
            overall = False
            rep.notes.append(
                f"nothing was compared: {len(all_funcs)} function(s) and "
                f"{n_insns} instruction(s) were found in the two "
                f"cubins, so equivalence is UNKNOWN rather than confirmed — "
                f"check that both objects disassemble and are not stripped")
        rep.encodings_identical = overall
        diffs = _diff_section_maps(oc_sections, sc_sections)
        for d in diffs:
            if "#" in d["section"]:
                rep.notes.append(f"duplicate ELF section name "
                                 f"{d['section'].split('#')[0]!r} — compared "
                                 "instance-by-instance")
        hard = [d for d in diffs if not d["may_differ"]]
        rep.sections_identical = not hard
        sections_ok = not hard
        if hard and overall:
            # text and encodings are identical and both sides used byte-identical argv,
            # so the residual diff is the module-id hash, nvcc's wobble, or real
            _check_cancel(cancel, "the nondeterminism proof")
            ok, nondet_secs, pnotes, pshape = _vf()._prove_nondet_diffs(
                orig_cu, oc, sc, sc_sections, hard, arch, opt, extra, tmp,
                oc_sections=oc_sections,
                witness_result=(wit_fut.result() if wit_fut is not None
                                else None),
                pre_witness=pre_witness,
                modid_witness=modid_witness)
            rep.notes += pnotes
            if ok:
                sections_ok = True
                rep.nondet_metadata_diffs = nondet_secs
                rep.nondet_proof = pshape
            else:
                rep.section_diffs = hard
        elif hard:
            rep.section_diffs = hard
        rep.identical = overall and sections_ok
        return rep
    finally:
        # reap the speculative witness on every exit
        if spec_ex is not None:
            if wit_fut is not None:
                try:
                    wit_fut.result()
                except Exception:
                    pass
            spec_ex.shutdown(wait=True)


def _verified_note(rep: EquivReport) -> str:
    """Exactly what a passing :func:`verify_equivalence` proved — no more."""
    if rep.same_tree:
        return ("nothing of this source's own was split, so the split build is the first compile "
                "itself: no second compile and no identity proof ran")
    if rep.scope:
        s = ("machine code verified identical FOR KERNEL(S) "
             + ", ".join(rep.scope)
             + " ONLY (instruction text + 128-bit encodings + per-kernel ELF "
             "sections byte-identical; the TU's other kernels and global "
             "sections are UNVERIFIED — kernel-scoped verification)")
    else:
        s = ("machine code verified identical (instruction text + 128-bit "
             "encodings + all non-debug ELF sections byte-identical; both "
             "sides compiled through one canonical proof link with "
             "identical argv — the ONE proof form)")
    if rep.nondet_metadata_diffs:
        # Select one proof-shape note; a neighboring claim cannot serve as fallback wording.
        how = {
            "modid-hash":
                "the split TU's own deterministic module-id hash "
                "(length-validated tight mask + content-perturbation "
                "witness)",
            "modid-mask":
                "the split TU's own module-id hash (length-validated tight "
                "mask: every other byte, filenames included, identical) — "
                "the content-perturbation witness that would confirm those "
                "exact entries move was NOT run, so this rests on the mask "
                "alone (KSCOPE_MODID_WITNESS=1 restores it)",
            "self-witness":
                "nvcc's per-invocation module-id wobble (proven by the "
                "self-witness recompile)",
        }.get(rep.nondet_proof,
              "an UNRECOGNISED module-id proof shape "
              + repr(rep.nondet_proof) + " — treat this claim as unproven")
        s += (" — EXCEPT section(s) " + ",".join(rep.nondet_metadata_diffs)
              + ", which differ only in " + how)
    return s


@dataclass
class GranularityReport:
    func: str
    orig_hist: Dict[int, int]
    split_hist: Dict[int, int]

    @property
    def orig_max(self) -> int:
        return max(self.orig_hist.values(), default=0)

    @property
    def split_max(self) -> int:
        return max(self.split_hist.values(), default=0)

    @property
    def orig_lines(self) -> int:
        return len(self.orig_hist)

    @property
    def split_lines(self) -> int:
        return len(self.split_hist)


def granularity(orig_cu: str, split_cu: str, arch: str = "sm_89",
                opt: str = "-O3", workdir: Optional[str] = None,
                extra: Optional[List[str]] = None,
                extra_split: Optional[List[str]] = None) -> List[GranularityReport]:
    """How finely each function's instructions are attributed to source lines in both builds
    (GranularityReport). ``extra`` and ``extra_split`` go on the command lines as given, as
    verify_equivalence's do."""
    tmp = workdir or tempfile.mkdtemp(prefix="lis_gran_")
    os.makedirs(tmp, exist_ok=True)
    oc = os.path.join(tmp, "orig.cubin")
    sc = os.path.join(tmp, "split.cubin")
    r1 = nvtools.compile_cubin(orig_cu, oc, arch=arch, opt=opt, extra=extra)
    r2 = nvtools.compile_cubin(split_cu, sc, arch=arch, opt=opt,
                               extra=(extra if extra_split is None else extra_split))
    # fail closed: never disassemble a stale cubin left in a reused workdir
    if r1.returncode != 0 or r2.returncode != 0:
        which = "orig" if r1.returncode != 0 else "split"
        err = nvtools.clip_stderr((r1 if r1.returncode != 0 else r2).stderr, 2000, 800)
        raise RuntimeError(f"granularity: {which} compile failed: {err}")
    obf = nvtools.by_function(nvtools.disasm(oc))
    sbf = nvtools.by_function(nvtools.disasm(sc))
    reps = []
    for fn in dict.fromkeys(list(obf) + list(sbf)):
        oh: Dict[int, int] = {}
        sh: Dict[int, int] = {}
        for i in obf.get(fn, []):
            if i.line is not None:
                oh[i.line] = oh.get(i.line, 0) + 1
        for i in sbf.get(fn, []):
            if i.line is not None:
                sh[i.line] = sh.get(i.line, 0) + 1
        reps.append(GranularityReport(fn, oh, sh))
    return reps
