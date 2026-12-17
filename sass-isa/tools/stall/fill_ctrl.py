#!/usr/bin/env python3
"""CLI for the sass_sched control-word scheduler: rewrite a cubin's stall and
yield fields (and, with --barriers, scoreboard bits 46-57) with generated,
functionally safe ones. Other projects should use the sass_sched package.

Usage:
  fill_ctrl.py --cubin K.cubin --patch OUT.cubin [--mode nvidia_mimicry]
  fill_ctrl.py --cubin K.cubin --diff       # score vs bits present
  fill_ctrl.py --cubin K.cubin --selftest   # zero fields, refill, compare
  fill_ctrl.py --cubin K.cubin --barriers [--strip-barriers] ...
        # with --selftest: strip barriers in memory, regenerate, gate on zero
        # verify_barriers hazards, report imitation of NVIDIA's barriers

Barriers come from the CFG-aware engine (BARRIERS_V1=1 forces the v1
straight-line one for A/B). The plain conservative refill runs the
barrier-flavor ladder below; --barrier-flavor keep|ladder|regen pins it.
Artifacts come from --data / SASS_SCHED_DATA (default: the checkout's scheduler/); sm_75 and
sm_89 need the bundle's tables_v7 graft.
"""

import argparse
import collections
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sass_sched import (ArtifactBundle, Scheduler, fill_cubin,  # noqa: E402
                        strip_barrier_bits)
from sass_sched.words import assert_legal_encoding  # noqa: E402
from rsi_core import paths as rsi_paths, sched_presets  # noqa: E402












FLAVOR_KEEP = "keep"
FLAVOR_REGEN = "regenerated"
# NVIDIA's plan, refused by the strict walk, repaired by monotone additions
FLAVOR_REPAIR = "repaired"
# not a ladder outcome: --strip-barriers alone cleared the plan ('keep' means
# bits 46-57 rode through unchanged)
FLAVOR_STRIPPED = "stripped"
# a reference-free Scheduler: input control words never read ('regenerated'
# keeps the input's reuse bits)
FLAVOR_REFFREE = "reference-free"
BARRIER_FLAVORS = (FLAVOR_KEEP, FLAVOR_REPAIR, FLAVOR_REGEN,
                   FLAVOR_STRIPPED, FLAVOR_REFFREE)

# The (rule, kind) classes the ladder may regenerate on; widening it needs
# silicon evidence.
FALLBACK_CLASSES = frozenset((("S4", "war-nosb"), ("S5", "missing-readb")))

POLICY_LADDER = "ladder"  # keep, fall back to regenerated on S4/S5 (default)
POLICY_KEEP = "keep"  # never fall back: the pre-ladder behavior (A/B)
POLICY_REGEN = "regen"  # regenerate first, never ride NVIDIA's plan
BARRIER_POLICIES = (POLICY_LADDER, POLICY_KEEP, POLICY_REGEN)

# env knobs (a policy passed in code always wins over all three)
ENV_FLAVOR = "SASS_SCHED_BARRIER_FLAVOR"  # keep | ladder | regen
ENV_NO_FALLBACK = "SASS_SCHED_NO_BARRIER_FALLBACK"  # 1 -> POLICY_KEEP
ENV_BARRIERS_FIRST = "SASS_SCHED_BARRIERS_FIRST"  # 1 -> POLICY_REGEN
# the repair rung: on by default, 0 for A/B
ENV_REPAIR = "SASS_SCHED_BARRIER_REPAIR"

_POLICY_ALIASES = {
    "auto": POLICY_LADDER, "fallback": POLICY_LADDER,
    "off": POLICY_KEEP, "nvidia": POLICY_KEEP, "none": POLICY_KEEP,
    "regenerate": POLICY_REGEN, "regenerated": POLICY_REGEN,
    "regen-first": POLICY_REGEN, "barriers": POLICY_REGEN,
}


_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def _bool_knob(name, env):
    """Absent or blank -> False; an unrecognized spelling raises ValueError
    rather than silently picking the default arm."""
    raw = str(env.get(name, "") or "").strip().lower()
    if not raw:
        return False
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean "
                     f"(true: {'/'.join(_TRUE)}; false: {'/'.join(_FALSE)})")


def barrier_policy(explicit=None, env=None):
    """The barrier-flavor policy: ``explicit`` > SASS_SCHED_BARRIER_FLAVOR >
    the two boolean knobs. Raises ValueError on an unknown policy, a bad
    boolean or contradicting booleans; absent or blank means not set."""
    env = os.environ if env is None else env
    if explicit is not None:
        p = _POLICY_ALIASES.get(str(explicit).strip().lower(),
                                str(explicit).strip().lower())
        if p not in BARRIER_POLICIES:
            raise ValueError(f"unknown barrier policy {explicit!r} "
                             f"(expected one of {BARRIER_POLICIES})")
        return p
    raw = str(env.get(ENV_FLAVOR, "") or "")
    if raw.strip():
        p = _POLICY_ALIASES.get(raw.strip().lower(), raw.strip().lower())
        if p not in BARRIER_POLICIES:
            raise ValueError(f"{ENV_FLAVOR}={raw!r} is not one of "
                             f"{BARRIER_POLICIES}")
        return p
    no_fb = _bool_knob(ENV_NO_FALLBACK, env)
    first = _bool_knob(ENV_BARRIERS_FIRST, env)
    if no_fb and first:
        raise ValueError(f"{ENV_NO_FALLBACK} and {ENV_BARRIERS_FIRST} are "
                         f"both set — they ask for opposite flavors; set "
                         f"{ENV_FLAVOR} instead")
    if no_fb:
        return POLICY_KEEP
    if first:
        return POLICY_REGEN
    return POLICY_LADDER


def repair_enabled(explicit=None, env=None):
    """Is the repair rung on? ``explicit`` wins, else SASS_SCHED_BARRIER_REPAIR
    (absent or blank -> on)."""
    if explicit is not None:
        return bool(explicit)
    env = os.environ if env is None else env
    raw = str(env.get(ENV_REPAIR, "") or "").strip().lower()
    if not raw:
        return True
    return _bool_knob(ENV_REPAIR, env)


def refusal_classes(hazards):
    """Sorted unique (rule, kind) classes of verifier records; ('?', '?') for a
    record without them, out of class by construction."""
    return sorted({(getattr(h, "rule", "?"), getattr(h, "kind", "?"))
                   for h in hazards})


def _fmt_classes(classes):
    return ", ".join(f"{r}:{k}" for r, k in classes)


def _fp64_nosb(h, texts, arch):
    """True for an S1 raw-nosb record on a variable-latency fp64 D-op: no stall
    protects it on silicon (E0011, E0420), so only a regenerated plan, which
    arms its barrier, can verify."""
    if texts is None or arch is None or h.rule != "S1" \
            or h.kind != "raw-nosb" or not (0 <= h.j < len(texts)):
        return False
    import verify_barriers as _vb
    from analyze_deps import classify_cached
    canon = _vb.ARCH_ALIAS.get(arch, arch)
    return (canon not in _vb.FP64_FIXED_LAT_ARCHES
            and classify_cached(texts[h.j])[3] in _vb.FP64_INORDER_ROOTS)


def fallback_verdict(ks, texts=None, arch=None):
    """``(fire, reason)``: may the ladder answer this keep-leg ``ks`` by
    regenerating? Only when it is refused solely by barrier records in
    ``FALLBACK_CLASSES`` (plus fp64 S1 raw-nosb with ``texts``/``arch``)."""
    bhaz = list(getattr(ks, "barrier_hazards", None) or ())
    haz = list(getattr(ks, "hazards", None) or ())
    if not bhaz:
        return False, ("no barrier refusal" if not haz else
                       f"stall-floor refusal only ({len(haz)} site(s))")
    if haz:
        return False, (
            f"stall-floor refusal ({len(haz)} site(s)) alongside "
            f"{len(bhaz)} barrier site(s) — regenerating the scoreboard "
            f"plan is not the fix for an under-spaced dependency")
    # only blocking records may trigger regeneration
    nonblocking = [h for h in bhaz if getattr(h, "sev", None) != "HAZ"]
    if nonblocking:
        return False, (f"non-blocking barrier records present (sev != 'HAZ'): "
                       f"{_fmt_classes(refusal_classes(nonblocking))} — the "
                       f"ladder answers only blocking S4/S5 refusals")
    rest = [h for h in bhaz if not _fp64_nosb(h, texts, arch)]
    classes = refusal_classes(rest)
    out = [c for c in classes if c not in FALLBACK_CLASSES]
    if out:
        return False, (f"barrier refusal classes outside the S4/S5 fallback "
                       f"set: {_fmt_classes(out)}")
    fp64 = len(bhaz) - len(rest)
    return True, (f"S4/S5 barrier refusal ({_fmt_classes(classes)}) on "
                  f"{len(rest)} site(s)"
                  + (f" + {fp64} unscoreboarded fp64 D-op result(s) "
                     f"(variable-latency family)" if fp64 else ""))


@dataclasses.dataclass
class BarrierFlavor:
    """Which barrier flavor produced a kernel's schedule, and why;
    ``keep_refusals`` keeps the keep leg's records verbatim."""
    schedule: object  # the KernelSchedule actually emitted
    flavor: str  # FLAVOR_KEEP | FLAVOR_REPAIR | FLAVOR_REGEN
    policy: str  # POLICY_* in force
    fell_back: bool = False  # keep refused -> repaired or regenerated
    keep_refusals: tuple = ()  # verify_barriers records from the keep leg
    reason: str = ""  # human-readable verdict
    repair: object = None  # sass_sched.repair.RepairResult when the rung ran

    @property
    def accepted(self):
        """True iff the emitted schedule passes the full fail-closed verify (and keeps every
        barrier of ptxas's that the realloc wait guard keeps: an infeasibility refuses)."""
        ks = self.schedule
        return not (ks.hazards or ks.barrier_hazards or getattr(ks, "infeasibilities", None))

    def note(self, name=""):
        who = f"{name}: " if name else ""
        s = (f"{who}barrier flavor {self.flavor} "
             f"(policy {self.policy}{', FALLBACK' if self.fell_back else ''})"
             f" — {self.reason}")
        if self.keep_refusals:
            s += (f"; keep-leg refusal retained: "
                  f"{_fmt_classes(refusal_classes(self.keep_refusals))} "
                  f"x{len(self.keep_refusals)}")
        return s


def _regen_schedule(sched, texts, his, addrs, want_yield, ptxas=None):
    'regen schedule.'
    n = len(texts)
    a = list(addrs) if addrs is not None else [16 * i for i in range(n)]
    return sched.schedule_kernel(
        texts, [strip_barrier_bits(h, t) for h, t in zip(his, texts)], addrs,
        want_yield=want_yield, want_barriers=True,
        ptxas=ptxas if ptxas is not None else (list(texts), list(his), a, list(range(n))))


def schedule_barrier_flavor(sched, texts, his, addrs=None, *,
                            want_yield=True, policy=None, name="",
                            repair=None, ptxas=None):
    """Schedule one kernel through the barrier-flavor ladder; returns a
    ``BarrierFlavor`` (acceptance: ``result.accepted``). ``repair`` (or
    SASS_SCHED_BARRIER_REPAIR) toggles the repair rung. Needs a conservative
    Scheduler: in exact mode no verifier runs on the keep leg. A
    reference-free Scheduler has no ladder (``FLAVOR_REFFREE``). ``ptxas``
    names the original program when ``his`` is not it (``fill_cubin`` with
    ``strip_barriers``), for the regen leg's wait guard."""
    mode = getattr(sched, "mode", None)
    if mode != "conservative":
        raise ValueError(
            f"schedule_barrier_flavor needs a conservative-mode Scheduler "
            f"(got mode={mode!r}): the keep leg's barrier verification and "
            f"the floor verification both run in conservative mode only, so "
            f"any other mode would report an UNVERIFIED schedule as accepted")
    pol = barrier_policy(policy)
    if getattr(sched, "reference_free", False):
        return BarrierFlavor(
            sched.schedule_kernel(texts, his, addrs, want_yield=True,
                                  want_barriers=True),
            FLAVOR_REFFREE, pol,
            reason="reference-free: the input's control words are not read")
    if pol == POLICY_REGEN:
        return BarrierFlavor(
            _regen_schedule(sched, texts, his, addrs, want_yield, ptxas),
            FLAVOR_REGEN, pol,
            reason="regeneration-first policy (NVIDIA's plan not tried)")
    keep = sched.schedule_kernel(texts, his, addrs, want_yield=want_yield,
                                 want_barriers=False)
    fire, why = fallback_verdict(keep, texts, getattr(sched, "arch", None))
    if pol == POLICY_KEEP:
        if fire:
            why = f"fallback DISABLED (policy=keep); would have fired: {why}"
        return BarrierFlavor(keep, FLAVOR_KEEP, pol,
                             keep_refusals=tuple(keep.barrier_hazards),
                             reason=why)
    rep = None
    if keep.barrier_hazards and not keep.hazards \
            and repair_enabled(repair):
        from sass_sched.repair import repair_plan
        rep = repair_plan(sched, texts, his, addrs, keep)
        if rep.accepted:
            return BarrierFlavor(
                rep.schedule, FLAVOR_REPAIR, pol, fell_back=True,
                keep_refusals=tuple(keep.barrier_hazards),
                reason=f"NVIDIA's plan repaired: {rep.reason}", repair=rep)
        why = f"{why}; repair failed: {rep.reason}"
    if not fire:
        return BarrierFlavor(keep, FLAVOR_KEEP, pol,
                             keep_refusals=tuple(keep.barrier_hazards),
                             reason=why, repair=rep)
    return BarrierFlavor(
        _regen_schedule(sched, texts, his, addrs, want_yield, ptxas),
        FLAVOR_REGEN, pol, fell_back=True,
        keep_refusals=tuple(keep.barrier_hazards), reason=why, repair=rep)


def selftest_stall(args, kernels, scheds):
    """Prove input-bit independence: schedule each kernel from its original
    words and from words with stall and yield neutralized in memory, and
    compare."""
    st_n = st_eq = st_under = y_eq = haz = 0
    invariant = True
    for k in kernels:
        sched = scheds[k["arch"]]
        ks = sched.schedule_kernel(k["texts"], k["his"], k["addrs"],
                                   want_yield=not args.no_yield)
        # FIX_PLAN B7: fail-loud encoding audit
        assert_legal_encoding(k["texts"], ks.stalls, ks.yields,
                              where=k.get("name", "?"), addrs=k["addrs"])
        neut = [h & ~(0x1F << 41) for h in k["his"]]
        ks2 = sched.schedule_kernel(k["texts"], neut, k["addrs"],
                                    want_yield=not args.no_yield)
        if ks.stalls != ks2.stalls or ks.yields != ks2.yields:
            invariant = False
        haz += len(ks.hazards)
        for i, hi in enumerate(k["his"]):
            st_n += 1
            st_eq += ks.stalls[i] == (hi >> 41) & 0xF
            st_under += ks.stalls[i] < (hi >> 41) & 0xF
            y_eq += ks.yields[i] == (hi >> 45) & 1
    print(f"selftest ({args.mode}, {st_n} instructions):")
    print(f"  refill-vs-compiler: stall exact {100*st_eq/st_n:.2f}% / "
          f"under {100*st_under/st_n:.3f}%, yield match "
          f"{100*y_eq/st_n:.2f}%")
    print(f"  input-bit independence: {'PASS' if invariant else 'FAIL'} "
          f"(predictions {'identical' if invariant else 'DIFFER'} with "
          f"stall+yield fields neutralized)")
    print(f"  hazards: {haz}")
    return invariant and haz == 0


def selftest_barriers(args, name, kernels, scheds):
    """Strip-and-regenerate barrier selftest for one cubin: neutralize bits
    46-57 in memory, regenerate, gate on zero blocking verify_barriers hazards,
    report bit-imitation vs NVIDIA's barriers, and calibrate the verifier on
    NVIDIA's original schedule."""
    import verify_barriers as vbar
    from analyze_deps import classify_cached

    n = pw = pr = ixw = ixw_n = ixr = ixr_n = 0
    wm_eq = wm_act = wm_act_eq = field_eq = 0
    gen_blk = orig_blk = orig_undoc = under_cover = refused = 0
    orig_cls = {}
    strip_diverge = 0
    cflows = collections.Counter()
    for k in kernels:
        sched = scheds[k["arch"]]
        stripped = [strip_barrier_bits(h, t) for h, t in zip(k["his"], k["texts"])]
        # the stripped words still name ptxas's program, so both runs keep the same barriers
        # (sass_sched.wait_keep)
        ks = sched.schedule_kernel(k["texts"], stripped, k["addrs"],
                                   want_yield=not args.no_yield,
                                   want_barriers=True,
                                   ptxas=(k["texts"], k["his"], k["addrs"],
                                          list(range(len(k["texts"])))))
        # FIX_PLAN B7: fail-loud encoding audit before any packing
        assert_legal_encoding(k["texts"], ks.stalls, ks.yields,
                              where=k.get("name", "?"), addrs=k["addrs"])
        # the API strips bits 46-57 up front: the original words must agree
        ko = sched.schedule_kernel(k["texts"], k["his"], k["addrs"],
                                   want_yield=not args.no_yield,
                                   want_barriers=True)
        if (ko.stalls, ko.yields, ko.wrtdb, ko.readb, ko.watdb) != \
                (ks.stalls, ks.yields, ks.wrtdb, ks.readb, ks.watdb):
            strip_diverge += 1
        cflows[ks.barrier_cflow] += 1
        gen_blk += len(ks.barrier_hazards)
        for hz in ks.barrier_hazards[:args.show]:
            print(f"    GEN-HAZARD {k['name'][:48]}: {hz}")
        # a plan the scheduler refused (a pin-plan or keep-* infeasibility) is no pass either
        refused += len(ks.infeasibilities)
        for hz in ks.infeasibilities[:args.show]:
            print(f"    REFUSED {k['name'][:48]}: {hz}")
        # FIX_PLAN B4: generated barrier coverage must be a superset of NVIDIA's
        u1 = vbar.undercoverage_vs_reference(
            k["texts"], k["his"], None,
            gen_fields=(ks.stalls, ks.wrtdb, ks.readb, ks.watdb),
            arch=k["arch"], addrs=k["addrs"], war_floors=True)
        under_cover += len(u1)
        for hz in u1[:args.show]:
            print(f"    UNDERCOVER {k['name'][:48]}: {hz}")
        # calibration: NVIDIA's own barriers through the verifier
        metas = [classify_cached(t) for t in k["texts"]]
        for hz in vbar.blocking(vbar.verify_barriers(
                k["texts"], k["his"], arch=k["arch"], war_floors=True,
                info=False, addrs=k["addrs"])):
            orig_blk += 1
            wl = vbar.classify_wl(hz, metas, k["texts"])
            orig_cls[wl or "UNCLASSIFIED"] = \
                orig_cls.get(wl or "UNCLASSIFIED", 0) + 1
            if wl is None:
                orig_undoc += 1
        # bit-imitation vs the original NVIDIA fields
        for i, hi in enumerate(k["his"]):
            n += 1
            ow, orr = (hi >> 46) & 7, (hi >> 49) & 7
            owm = (hi >> 52) & 0x3F
            gw, gr, gm = ks.wrtdb[i], ks.readb[i], ks.watdb[i]
            pw += (ow != 7) == (gw != 7)
            pr += (orr != 7) == (gr != 7)
            if ow != 7 and gw != 7:
                ixw_n += 1
                ixw += ow == gw
            if orr != 7 and gr != 7:
                ixr_n += 1
                ixr += orr == gr
            wm_eq += owm == gm
            if owm or gm:
                wm_act += 1
                wm_act_eq += owm == gm
            field_eq += (ow, orr, owm) == (gw, gr, gm)
    ok = gen_blk == 0 and refused == 0 and strip_diverge == 0 and under_cover == 0
    print(f"  [{name}] barrier strip-and-regenerate "
          f"({len(kernels)} kernels, {n} inst):")
    print(f"    engine: {dict(sorted(cflows.items()))}")
    print(f"    regenerated hazards: {gen_blk} "
          f"({'PASS' if gen_blk == 0 else 'FAIL'} — gate is ZERO)")
    print(f"    refused plans: {refused} "
          f"({'PASS' if refused == 0 else 'FAIL'} — gate is ZERO)")
    print(f"    >=-NVIDIA coverage (B4 U1): {under_cover} under-covered "
          f"({'PASS' if under_cover == 0 else 'FAIL'} — gate is ZERO)")
    print(f"    original-vs-stripped input: "
          f"{'PASS' if strip_diverge == 0 else 'FAIL'} "
          f"({strip_diverge} kernels diverge)")
    print(f"    imitation vs NVIDIA: wrtdb presence {100*pw/n:.2f}%, "
          f"readb presence {100*pr/n:.2f}%")
    print(f"    index exact|both: W {100*ixw/max(ixw_n,1):.1f}% "
          f"({ixw_n}), R {100*ixr/max(ixr_n,1):.1f}% ({ixr_n}); "
          f"watdb exact {100*wm_eq/n:.2f}% "
          f"({100*wm_act_eq/max(wm_act,1):.1f}% on {wm_act} active); "
          f"bits46-57 {100*field_eq/n:.2f}%")
    cal_ok = orig_undoc == 0
    print(f"    NVIDIA-original calibration: {orig_blk} blocking "
          f"({dict(sorted(orig_cls.items()))}), undocumented "
          f"{orig_undoc} ({'PASS' if cal_ok else 'FAIL'})")
    return ok and cal_ok


def selftest(args):
    import extract_dataset
    from regflow.program import kernel_encodings, name_hidden_desc
    ok = True
    all_kernels = []
    for cubin in args.cubin:
        _, kernels, err = extract_dataset.parse_cubin(cubin)
        if err:
            sys.exit(f"disassembly failed ({cubin}): {err}")
        for k in kernels:  # the sm_8x descriptor pairs, as fill_cubin names them
            k["texts"] = name_hidden_desc(k["arch"], k["texts"], kernel_encodings(k))
        all_kernels.append((os.path.basename(cubin), kernels))
    scheds = {}
    for _, kernels in all_kernels:
        for k in kernels:
            if k["arch"] not in scheds:
                # The selftest checks Python's predictions, with ptxas= and no words=, which only Python takes.
                scheds[k["arch"]] = Scheduler(k["arch"], sched_presets.parse(args.mode).engine,
                                              ArtifactBundle(args.data), python=True)
    flat = [k for _, ks in all_kernels for k in ks]
    ok &= selftest_stall(args, flat, scheds)
    if args.barriers:
        print("barrier selftest (strip bits 46-57 in memory, regenerate, "
              "fail-closed verify):")
        for name, kernels in all_kernels:
            ok &= selftest_barriers(args, name, kernels, scheds)
        print(f"barrier selftest: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubin", required=True, action="append",
                    help="input cubin (repeatable in --selftest)")
    ap.add_argument("--patch", default=None)
    ap.add_argument("--mode", choices=tuple(  # +rows needs a grant and a label: inline SASS only
                        s for s in sched_presets.spellings(product=False) + tuple(sched_presets.ALIASES)
                        if "rows" not in sched_presets.parse(s).options),
                    default=None, metavar="PRESET",
                    help="the scheduling preset. Use nvidia_mimicry (the default), conservative, "
                         "conservative_edits, exact, ultraslow or nvidia_mimicry_nocap. "
                         "The hardware and nvidia_mimicry+throughput modes produce a report only.")
    ap.add_argument("--diff", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-yield", action="store_true")
    ap.add_argument("--barriers", action="store_true",
                    help="also generate scoreboard barriers (bits 46-57; "
                    "fail-closed on any verify_barriers hazard)")
    ap.add_argument("--strip-barriers", action="store_true",
                    help="neutralize the input's barrier bits in memory "
                    "before scheduling (output needs --barriers)")
    ap.add_argument("--allow-hazards", action="store_true")
    ap.add_argument("--barrier-flavor", choices=list(BARRIER_POLICIES),
                    default=None,
                    help="barrier-flavor policy for the plain conservative "
                    "refill (neither --barriers nor --strip-barriers): "
                    "'ladder' (default) rides NVIDIA's scoreboard plan and "
                    "regenerates only on an S4 war-nosb / S5 missing-readb "
                    "refusal; 'keep' never falls back (pre-ladder A/B); "
                    "'regen' regenerates first.  Env equivalents: "
                    f"{ENV_FLAVOR}, {ENV_NO_FALLBACK}=1, "
                    f"{ENV_BARRIERS_FIRST}=1")
    ap.add_argument("--show", type=int, default=4,
                    help="hazard records printed per kernel in --selftest")
    ap.add_argument("--data", default=rsi_paths.sched_data_dir(),
                    help="path to the scheduler directory in the checkout (default: "
                    "SASS_SCHED_DATA, else this checkout's scheduler/)")
    args = ap.parse_args()
    if args.mode is None:
        # the global level (KG_SCHED_DEFAULT), else the built-in default, which alone says it changed
        try:
            chosen = sched_presets.global_default()
        except sched_presets.SchedSpellingError as e:
            sys.exit(f"fill_ctrl: {e}")
        if chosen is None:
            print(f"fill_ctrl: {sched_presets.DEFAULT_CHANGE_NOTICE} (--mode conservative)",
                  file=sys.stderr)
        args.mode = chosen.spelling if chosen else sched_presets.DEFAULT

    if args.selftest:
        selftest(args)
        return
    if len(args.cubin) != 1:
        sys.exit("multiple --cubin only supported with --selftest")

    # FIX_PLAN B7 runs inside fill_cubin, on the exact words before the copy
    rep = fill_cubin(args.cubin[0], args.patch, mode=args.mode,
                     want_yield=not args.no_yield,
                     want_barriers=args.barriers,
                     strip_barriers=args.strip_barriers,
                     fail_on_hazard=not args.allow_hazards,
                     artifacts=ArtifactBundle(args.data),
                     barrier_flavor=args.barrier_flavor)
    if args.diff or not args.patch:
        print(rep.summary())
    # per kernel: the winning plan and the refusal that made NVIDIA's lose
    for name, flavor in sorted(rep.barrier_flavors.items()):
        hz = rep.ladder_fallbacks.get(name)
        if hz:
            print(f"barrier flavor [{name[:56]}]: {flavor} (LADDER FALLBACK "
                  f"— keep refused by {_fmt_classes(refusal_classes(hz))} "
                  f"on {len(hz)} site(s))")
            for h in hz[:args.show]:
                print(f"    KEEP-REFUSAL {h}")
        elif args.diff or not args.patch:
            print(f"barrier flavor [{name[:56]}]: {flavor}")
    if args.patch:
        print(f"wrote {args.patch} ({rep.n_patched} instructions)")


if __name__ == "__main__":
    main()
