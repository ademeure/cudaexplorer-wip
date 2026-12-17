#!/usr/bin/env python3
"""Decision logic for the llm.c SASS-identity gate (``tests/test_ci_verify_llmc.py``).

A module rather than a bash heredoc so each way to pass vacuously (unattributed section diffs,
symbol-wide allowlisting, a vanished kernel, ``EXPECT_KERNELS=0``, a stage proving nothing) is
a tested function (``tests/test_ci_verify.py``). Heavy imports live inside :func:`verify_one`,
so testing the judgement needs no toolchain.
"""
from __future__ import annotations

import contextlib
import glob
import os
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

# (arch, parse mode, stage, file, mangled symbol)
Key = Tuple[str, str, str, str, str]

STAGES = ("file", "tree")
STAGE_LABEL = {
    "file": "single-file split_source — headers untouched by construction",
    "tree": ("whole-tree split_tree — the project-file closure, which is "
             "what the product runs"),
}

# Known divergences, keyed by (arch, parse mode, stage, file, mangled symbol) and fingerprinted.
# Lowering the expected count would hide the next divergence too, so every exception is named:
# an unlisted divergence fails, a listed one that stops diverging is STALE, one never compiled
# is MISSING. Parse mode and stage are in the key because each reads differently. The value
# pins the measured shape (counts, row, opcodes, not register numbers, which renumber across
# CUDA patches), so unrelated wrong code in the same function fails again.
#
# Retired example: the shim once declared device min/max as one template returning its first
# argument's type, so `min(int, unsigned)` became int where nvcc returns unsigned (IMNMX.U32 vs
# IADD3). The shim now carries crt/math_functions.h's overloads.
_SOFTMAX7_RETIRED = {
    "counts": (832, 832),
    "row": 152,
    "opcodes": ("IMNMX.U32", "IADD3"),
    "text": True,      # a TEXT divergence, not encoding-only
    # Sections this divergence drags in: `.text.<symbol>` itself, and `.strtab` because
    # _prove_metadata_diffs is all-or-nothing per file, so the genuinely path-derived sections
    # arrive unproven with it. Any other section is a residue and fails.
    "sections": (".strtab", ".text._Z23softmax_forward_kernel7PfPKfii"),
    "why": "softmax_forward_kernel7: a toolkit's selection change in the "
           "x[min(C-1, i+u*blockDim.x)] unrolled read loop (IMNMX.U32 vs "
           "IADD3); instruction count identical at 832",
}
RETIRED_DIVERGENT: Dict[Key, dict] = {
    ("sm_89", "shim", "file", "softmax_forward.cu",
     "_Z23softmax_forward_kernel7PfPKfii"): _SOFTMAX7_RETIRED,
    ("sm_89", "shim", "tree", "softmax_forward.cu",
     "_Z23softmax_forward_kernel7PfPKfii"): _SOFTMAX7_RETIRED,
}
# Empty: every pinned kernel is SASS-identical in both parse modes. New entries need the full
# fingerprint shape above.
KNOWN_DIVERGENT: Dict[Key, dict] = {}


def load_inventory(path: str) -> List[Tuple[str, str]]:
    """Parse ``<file> <mangled symbol>`` lines (``#`` comments). The expectation is the set: a
    bare count stays 55 when one kernel vanishes and another appears."""
    out: List[Tuple[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"malformed inventory line: {line!r}")
            out.append((parts[0], parts[1]))
    return sorted(set(out))


def expect_env_problem(env_value: str, expect: int) -> str:
    """Why ``EXPECT_KERNELS`` is unusable, or "": it is a tripwire against editing the count
    without the inventory, and 0 once switched the only count check off."""
    env_value = (env_value or "").strip()
    if not env_value:
        return ""
    if not env_value.isdigit() or int(env_value) <= 0:
        return (f"EXPECT_KERNELS={env_value!r} — must be a positive count "
                "(0 used to switch the check off entirely).")
    if int(env_value) != expect:
        return (f"EXPECT_KERNELS={env_value} but the pinned inventory has "
                f"{expect} kernels — one was edited without the other.")
    return ""


def fingerprint_mismatch(fp: dict, x) -> str:
    if (x.orig_count, x.split_count) != tuple(fp["counts"]):
        return (f"instruction counts {x.orig_count}/{x.split_count}, "
                f"allowlist measured {fp['counts'][0]}/{fp['counts'][1]}")
    fd = x.first_diff or x.first_encoding_diff
    if fd is None:
        return "no first-differing row to compare with"
    if bool(x.first_diff) is not bool(fp.get("text", True)):
        kind = "TEXT" if x.first_diff else "ENCODING-only"
        return f"the divergence is now {kind}, which is not what was measured"
    if fd[0] != fp["row"]:
        return f"first differs at row {fd[0]}, allowlist measured {fp['row']}"
    got = tuple((s or "").split()[0] if (s or "").split() else ""
                for s in (fd[1], fd[2]))
    if got != tuple(fp["opcodes"]):
        return (f"first diff is {got[0]} -> {got[1]}, allowlist measured "
                f"{fp['opcodes'][0]} -> {fp['opcodes'][1]}")
    return ""


class FileVerdict:

    def __init__(self) -> None:
        self.seen: List[Tuple[str, str]] = []     # (file, symbol)
        self.matched: List[Key] = []              # allowlist entries honoured
        self.stale: List[Key] = []                # allowlisted but identical
        self.unexpected: List[str] = []
        self.known_here: List[str] = []
        self.problems: List[str] = []
        self.identical = 0
        self.total = 0

    @property
    def flag(self) -> str:
        if self.unexpected or self.problems:
            return "!! "
        if self.identical == self.total and not self.known_here:
            return "OK "
        return "~~ "


def classify(stage: str, name: str, rep, arch: str, mode: str,
             known: Optional[Dict[Key, dict]] = None) -> FileVerdict:
    """Judge one verified pair. A pair can be non-identical with every parsed function
    identical (verify_equivalence's section-byte tier catches dropped rows, moved targets,
    duplicate .text); that case used to pass."""
    known = KNOWN_DIVERGENT if known is None else known
    v = FileVerdict()
    for x in rep.functions:
        v.seen.append((name, x.func))
        v.total += 1
        key = (arch, mode, stage, name, x.func)
        fp = known.get(key)
        if x.identical:
            v.identical += 1
            # a listed entry that stopped diverging must go, or it becomes a silent exemption
            if fp:
                v.stale.append(key)
            continue
        if not fp:
            v.unexpected.append(x.func)
            continue
        why = fingerprint_mismatch(fp, x)
        if why:
            v.unexpected.append(
                f"{x.func} (allowlisted, but the divergence CHANGED: {why})")
        else:
            v.matched.append(key)
            v.known_here.append(x.func)

    # Unproven section differences count on their own: gating them on every function being
    # identical let one allowlisted divergence hide every section diff in the cubin. A matched
    # entry's declared `sections` are the exception.
    allowed = set()
    for k in v.matched:
        allowed |= set((known.get(k) or {}).get("sections", ()))
    residue = [d for d in rep.section_diffs
               if str((d or {}).get("section", d)) not in allowed]
    if residue:
        v.problems.append(
            f"[{stage}] {name}: {len(residue)} ELF section difference(s) "
            "outside the debug allowlist that no proof and no allowlisted "
            "divergence accounts for: "
            + ", ".join(str((d or {}).get("section", d)) for d in residue[:6]))
    elif not rep.identical and all(x.identical for x in rep.functions):
        v.problems.append(
            f"[{stage}] {name}: the pair is NOT identical yet every parsed "
            f"function is, and no section diff explains it "
            f"(sections_identical={rep.sections_identical})")
    if v.unexpected:
        v.problems.append(
            f"[{stage}] {name}: {v.identical}/{v.total} identical "
            f"(unexpected: " + ", ".join(v.unexpected) + ")")
    return v


def stage_problems(stage: str, arch: str, mode: str, files_verified: int,
                   seen: Sequence[Tuple[str, str]],
                   matched: Sequence[Key], stale: Sequence[Key],
                   inventory: Sequence[Tuple[str, str]],
                   known: Optional[Dict[Key, dict]] = None
                   ) -> Tuple[List[str], List[Tuple[str, str]],
                              List[Tuple[str, str]]]:
    """Stage-wide checks. Returns (problems, missing_symbols, new_symbols)."""
    known = KNOWN_DIVERGENT if known is None else known
    problems: List[str] = []
    if not files_verified:
        problems.append(f"[{stage}] no source file was verified at all — an "
                        "empty corpus is not a passing gate")
    if stale:
        problems.append(
            f"[{stage}] KNOWN_DIVERGENT entries that are now IDENTICAL — "
            "delete them, or they exempt a kernel nobody is checking: "
            + ", ".join(f"{k[3]}:{k[4]}" for k in stale))
    # an allowlisted kernel never compiled vanished; nothing else would notice
    applicable = {k for k in known
                  if k[0] == arch and k[1] == mode and k[2] == stage}
    # Compiled, not classified: a changed fingerprint is in neither matched nor stale and must
    # not also read "not compiled at all".
    compiled = set(seen)
    missing_known = sorted(k for k in applicable
                           if (k[3], k[4]) not in compiled)
    if missing_known:
        problems.append(
            f"[{stage}] KNOWN_DIVERGENT entries whose kernel was not compiled "
            "at all: " + ", ".join(f"{k[3]}:{k[4]}" for k in missing_known))

    got = sorted(seen)
    want = sorted(inventory)
    missing = [x for x in want if x not in set(got)]
    new = [x for x in got if x not in set(want)]
    if got != want:
        problems.append(
            f"[{stage}] kernel inventory does not match the pinned list "
            f"({len(got)} seen, {len(want)} pinned; {len(missing)} missing, "
            f"{len(new)} new)")
    return problems, missing, new


def tree_vacuity_problems(headers: Dict[str, List[str]]) -> List[str]:
    """The tree stage's anti-vacuity check: it exists to prove rewritten headers, so every TU
    must rewrite a project header (all 11 llm.c files reach common.h). "At least one" would
    pass with ten of eleven silent no-ops."""
    if not headers:
        return []
    bare = sorted(n for n, h in headers.items() if not h)
    if bare:
        return [f"[tree] {len(bare)} of {len(headers)} verified files "
                "rewrote NO project header — this stage exists to cover the "
                "header transformation the single-file stage cannot reach, "
                "and for these it covered nothing: " + ", ".join(bare[:8])]
    return []


def verify_one(stage: str, path: str, corpus: str, arch: str, arch_num: int,
               tmp: str):
    """Split and verify one file under one stage -> ``(rep, stmts_transformed, headers_rewritten)``."""
    from lineinfo_split.splitter import split_source, split_tree
    from lineinfo_split.verify import (EquivReport, compile_linked_pair,
                                       make_modid_witness, mint_proof_link,
                                       point_proof_link, release_proof_link,
                                       verify_equivalence)

    def _linked_rep(work: str, orig_root: str, split_root: str,
                    main_rel: str, map_includes: bool):
        """Both sides through the per-file proof link with identical argv. ``map_includes``:
        the tree stage maps ``-I <corpus>`` through the link too; the file stage keeps it
        real (its headers are outside the proof subject)."""
        link = mint_proof_link(work)
        try:
            oc = os.path.join(work, "orig.cubin")
            sc = os.path.join(work, "split.cubin")
            spell, extra, r1, r2 = compile_linked_pair(
                link, orig_root, split_root, main_rel,
                arch=arch, opt="-O3", base_extra=["-I", corpus], oc=oc, sc=sc,
                map_includes=map_includes)
            if r1 is not None and r1.returncode != 0:
                rep = EquivReport(arch=arch, identical=False)
                rep.orig_error = r1.stderr[-2000:]
                return rep
            return verify_equivalence(
                spell, spell, arch=arch, extra=extra, extra_split=extra,
                workdir=work, reuse_orig=True, split_result=r2,
                pre_witness=lambda: point_proof_link(link, orig_root),
                modid_witness=make_modid_witness(
                    link, split_root, main_rel, spell, extra, arch, "-O3",
                    work))
        finally:
            release_proof_link(link)

    # the work dir is the file's own name: files verify concurrently, and '.' -> '_' once
    # mapped a.b.cu and a_b.cu to one dir
    name = os.path.basename(path)
    if stage == "file":
        work = os.path.join(tmp, "single_" + name)
        out = os.path.join(work, "split", name)   # SAME basename as the orig
        os.makedirs(os.path.dirname(out), exist_ok=True)
        r = split_source(path, output_path=out, arch=arch_num,
                         extra_includes=[corpus])
        rep = _linked_rep(work, os.path.dirname(os.path.realpath(path)),
                          os.path.dirname(out), name, map_includes=False)
        return rep, r.stmts_transformed, []

    work = os.path.join(tmp, "tree", name)
    shadow = os.path.join(work, "shadow")
    r = split_tree(path, project_root=corpus, shadow_dir=shadow,
                   arch=arch_num, extra_includes=[corpus])
    # files[0] is the main .cu; which closure headers were rewritten is the point of the stage
    headers = [x.path for x in r.files[1:] if x.output_src != x.orig_src]
    rep = _linked_rep(work, corpus, shadow, r.files[0].path,
                      map_includes=True)
    return rep, r.stmts_transformed, headers


class _WorkerError(Exception):
    """A pool worker's exception as type name and message (objects need not pickle)."""

    def __init__(self, type_name: str, message: str) -> None:
        super().__init__(message)
        self.type_name = type_name


def _verify_one_carried(*args):
    try:
        return ("ok", verify_one(*args))
    except Exception as e:                          # noqa: BLE001
        return ("err", type(e).__name__, str(e))


def jobs_from_env(value: Optional[str], cpus: Optional[int]) -> int:
    """``CI_VERIFY_JOBS``: files verified at once in worker processes; unset ``min(4, cpus)``,
    ``1`` serial in-process, anything invalid refuses."""
    if value is None or not value.strip():
        return max(1, min(4, cpus or 1))
    n = int(value)                                  # ValueError: refuse
    if n < 1:
        raise ValueError(f"CI_VERIFY_JOBS must be >= 1, not {value!r}")
    return n


def run_stage(stage: str, corpus: str, arch: str, mode: str, arch_num: int,
              tmp: str, inventory: Sequence[Tuple[str, str]], pool=None
              ) -> Tuple[List[str], Dict[str, List[str]]]:
    """Verify and judge every ``*.cu`` of ``corpus`` under ``stage``; with ``pool`` files verify
    in parallel, but judging and printing stay in sorted order, so output is byte-identical."""
    problems: List[str] = []
    seen: List[Tuple[str, str]] = []
    matched: List[Key] = []
    stale: List[Key] = []
    headers: Dict[str, List[str]] = {}
    files_verified = ok_files = tot_k = ok_k = known_k = 0
    print(f"\n-- [{stage}] {STAGE_LABEL[stage]}")
    paths = sorted(glob.glob(os.path.join(corpus, "*.cu")))
    futures = {p: pool.submit(_verify_one_carried, stage, p, corpus, arch,
                              arch_num, tmp) for p in paths} if pool else {}
    for path in paths:
        name = os.path.basename(path)
        try:
            if pool is None:
                rep, nsplit, hdr = verify_one(stage, path, corpus, arch,
                                              arch_num, tmp)
            else:
                got = futures[path].result()
                if got[0] != "ok":
                    raise _WorkerError(got[1], got[2])
                rep, nsplit, hdr = got[1]
        except Exception as e:                      # noqa: BLE001
            kind = getattr(e, "type_name", type(e).__name__)
            print(f"  ERR {name:22} {kind}: {e}")
            problems.append(f"[{stage}] {name}: {kind}: {e}")
            continue
        if rep.orig_error or rep.split_error:
            print(f"  ERR {name:22} compile error "
                  f"(orig={bool(rep.orig_error)} split={bool(rep.split_error)})")
            problems.append(f"[{stage}] {name}: compile error")
            continue
        if stage == "tree":
            headers[name] = hdr
        files_verified += 1
        ok_files += int(rep.identical)
        v = classify(stage, name, rep, arch, mode)
        seen += v.seen
        matched += v.matched
        stale += v.stale
        problems += v.problems
        tot_k += v.total
        ok_k += v.identical
        known_k += len(v.known_here)
        note = ""
        if v.known_here:
            note += "  [known: " + ", ".join(v.known_here) + "]"
        if hdr:
            note += "  [hdr: " + ", ".join(hdr) + "]"
        print(f"  {v.flag}{name:22} split={nsplit:3}  "
              f"{v.identical}/{v.total} kernels identical{note}")

    print(f"  == [{stage}] {ok_files}/{files_verified} files, {ok_k}/{tot_k} "
          "device kernels fully SASS-identical"
          + (f" (+{known_k} known-divergent)" if known_k else "") + " ==")

    sp, missing, new = stage_problems(stage, arch, mode, files_verified, seen,
                                      matched, stale, inventory)
    problems += sp
    for x in missing:
        print(f"     MISSING  {x[0]} {x[1]}")
    for x in new:
        print(f"     NEW      {x[0]} {x[1]}")
    if new and not missing:
        print("     (if these are intended, append them to the pinned "
              "inventory)")
    return problems, headers


def main(argv: Sequence[str], jobs: int = 1) -> int:
    """The gate; ``jobs`` > 1 verifies files in worker processes (callers importing it get 1)."""
    arch, corpus, expect_file = argv[1], argv[2], argv[3]
    mode = os.environ.get("LINEINFO_SPLIT_PARSE_MODE", "shim")
    arch_num = int("".join(c for c in arch if c.isdigit())) * 10  # sm_89 -> 890
    run_tree = os.environ.get("SKIP_TREE", "") != "1"

    try:
        inventory = load_inventory(expect_file)
    except (OSError, ValueError) as e:
        print(f"FAIL: {e}")
        return 1
    if not inventory:
        print(f"FAIL: {expect_file} pins ZERO kernels — a gate with an empty "
              "expectation passes on an empty corpus.")
        return 1
    bad = expect_env_problem(os.environ.get("EXPECT_KERNELS", ""),
                             len(inventory))
    if bad:
        print(f"FAIL: {bad}")
        return 1

    # a per-run dir: /tmp is a shared tmpfs, and a fixed file let concurrent runs verify each
    # other's bytes
    with tempfile.TemporaryDirectory(prefix="ci_verify_") as tmp, \
            _pool(jobs) as pool:
        problems, _ = run_stage("file", corpus, arch, mode, arch_num, tmp,
                                inventory, pool=pool)
        if run_tree:
            tprob, headers = run_stage("tree", corpus, arch, mode, arch_num,
                                       tmp, inventory, pool=pool)
            problems += tprob
            problems += tree_vacuity_problems(headers)
            rewrote = sorted(n for n, h in headers.items() if h)
            if rewrote:
                print(f"\n  [tree] project headers rewritten in "
                      f"{len(rewrote)}/{len(headers)} files — the "
                      "transformation stage 1 cannot see")
        else:
            print("\n  [tree] SKIPPED (SKIP_TREE=1) — the stage that covers "
                  "what production does did not run; this result is stage 1 "
                  "only.")

    print()
    if problems:
        print("FAIL:")
        for p in problems:
            print(f"   - {p}")
        return 1
    if not run_tree:
        # not a pass and not spelled like one: exit-status-only CI must not record green
        print(f"INCOMPLETE (exit 2): the {len(inventory)} pinned device "
              "kernels are accounted for in the single-file stage, but "
              "SKIP_TREE=1 disabled the stage that covers what production "
              "does. This is not a PASS.")
        return 2
    print(f"PASS: all {len(inventory)} pinned device kernels accounted for in "
          "the single-file AND whole-tree stages.")
    return 0


@contextlib.contextmanager
def _pool(jobs: int):
    """None for ``jobs == 1``, else ``jobs`` spawned workers (libclang loads fresh there, never
    forked); workers start on the first submit."""
    if jobs <= 1:
        yield None
        return
    import concurrent.futures
    import multiprocessing
    ex = concurrent.futures.ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("spawn"))
    try:
        yield ex
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    try:
        _jobs = jobs_from_env(os.environ.get("CI_VERIFY_JOBS"), os.cpu_count())
    except ValueError as e:
        print(f"FAIL: CI_VERIFY_JOBS: {e}")
        sys.exit(1)
    print(f"ci_verify: {_jobs} file(s) at a time (CI_VERIFY_JOBS)")
    sys.exit(main(sys.argv, jobs=_jobs))
