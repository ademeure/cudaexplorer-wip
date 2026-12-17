#!/usr/bin/env python3
"""Does every line the ISA atlas composes assemble? A sweep of the atlas's
picks over lines that do.

Starting from corpus examples that assemble, each line is read as the page reads it (isa_atlas.py
`resolve`), every pick the page offers is applied (atlas_compose_sweep.mjs runs viewer/atlas.js),
and the composed line goes to the in-process assembler. Classes: assembles, repaired (Atlas.settle
found a repair that keeps what the reader wrote), placeholder (an explicit token for the reader),
refusal (an assembler guard), flagged (the page says it does not assemble), silent (presented as
finished, does not assemble: the bug), dropped (builds without an operand the head has no slot for;
counted apart), rewritten (means other than the reader wrote; must be 0), infra (no judgement).

  python3 tools/atlas_compose_sweep.py [--fast] [--arch sm_103a --ops IMAD,LDG --json out.json]

One process per SM, in turn (a resident assembler takes a few GB). Exit 1 on any silent or rewritten
line, 3 when some went unjudged.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)

# The fleet's one definition.
from rsi_core.arches import ALL_ARCHS  # noqa: E402

CLASSES = ("assembles", "repaired", "dropped", "placeholder", "refusal", "flagged", "silent", "rewritten", "infra")
# --fast: common ops (those an SM lacks are skipped).
FAST_OPS = ("IMAD", "IADD3", "LOP3", "ISETP", "FFMA", "LDG", "STG", "SHF", "MOV", "LEA")
FAST_ARCH = "sm_103a"
CHUNK = 400


def _schemas_dir() -> str:
    return os.environ.get("SASS_ISA_SCHEMAS_DIR") or os.path.join(_ROOT, "schemas")


def _mem_available_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) / 1e6
    except OSError:
        pass
    return float("inf")


# Assembling.
def _verdicts(asm, SA, texts):
    """{text: dict | AssembleError} in chunks; a chunk the oracle cannot serve is retried line by
    line."""
    out = {}
    todo = sorted(set(texts))
    for k in range(0, len(todo), CHUNK):
        part = todo[k:k + CHUNK]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                res = asm.assemble_batch(part)
            except SA.AssembleError:
                res = []
                for t in part:
                    try:
                        res.append(asm.assemble(t))
                    except SA.AssembleError as e:
                        res.append(e)
        out.update(zip(part, res))
    return out


def _kind(SA, v) -> str:
    """assembles, refusal, infra, or failed, as viewer/server/decode.py _refusal_kind reads an
    exception."""
    if isinstance(v, dict):
        # A UR past the silicon limit encodes but faults: the page reads the advisory as a refusal.
        return "refusal" if v.get("ur_range") else "assembles"
    infra = (SA.OracleUnavailableError, SA.LegalityUnavailableError, SA.LegalityIdentityError,
             SA.ControlWordUnvouchedError)
    if isinstance(v, infra) or not isinstance(v, SA.AssembleError):
        return "infra"
    if type(v) is SA.AssembleError or isinstance(v, SA.ControlWordError):
        return "failed"
    return "refusal"


_VK = re.compile(r"^(?:\d+\.)?[A-Z][A-Z0-9_]*(?:_[0-9A-Fa-f]+)?[^:]*: ")


def _reason(v) -> str:
    """The first reason, without its variant key: 'cannot clear extra token 'IADD''."""
    rs = list(getattr(v, "reasons", None) or [])
    first = rs[0] if rs else str(v)
    first = _VK.sub("", first).replace("dedup-retry: ", "")
    return re.sub(r"\b0x[0-9a-fA-F]+\b", "0x…", first)[:120]


# The page's check.
def classify(e, kind_of, cls_of=lambda t: None, echo_of=lambda t: None):
    """One composed line as the page's check leaves it (atlas.js settleLine, checkOf) -> (class,
    fill, judged). `kind_of`: the assembler's verdict on a text; `cls_of`: the exception class;
    `fill`: whether an unfinished line builds once filled; `judged`: the text whose verdict says
    why. Without `checkable` (a page before the check) a failure is silent. A ready line that
    holds something else in the reader's slots, or reads back a value in a head-read slot
    (`echo_of`), is rewritten."""
    asked = e.get("ask") if e.get("checkable") else None
    judged = asked or e["line"]
    k = kind_of(judged) or "unasked"
    ok = None
    # settleLine: a plain failure tries every repair; an elision refusal only those that add an
    # operand.
    elided = k == "refusal" and str(cls_of(judged) or "").startswith("Elided")
    if asked and (k == "failed" or elided):
        ok = next((r for r in e.get("repairs") or []
                   if (r.get("add") or not elided) and kind_of(r["line"]) == "assembles"), None)
        if ok:
            judged, k = ok["line"], "assembles"
    if e.get("unfinished") or (ok and ok.get("show")):
        # Whether filling placeholders builds is said only when the page could ask (checkOf).
        fill = ("unchecked" if not asked or k in ("infra", "unasked")
                else "fillable" if k == "assembles" else "refused" if k == "refusal" else "unfilled")
        return "placeholder", fill, judged
    # The assembler's spelling puts a value in a head-read slot: a page that reads it back hands the
    # slot to the reader; one that does not goes out ready meaning something else.
    if k == "assembles" and _rewrites(e, ok):
        return "rewritten", None, judged
    # echo_of(text): {hand: [slot], otherwise: bool}.
    echo = (echo_of(judged) or {}) if k == "assembles" else {}
    if echo.get("hand"):
        return ("placeholder", "fillable", judged) if e.get("echoAware") else ("rewritten", None, judged)
    if echo.get("otherwise"):
        return ("flagged", None, judged) if e.get("echoAware") else ("rewritten", None, judged)
    if k == "assembles" and (e.get("dropped") or (ok or {}).get("drop")):
        # Builds without an operand the reader wrote (the head has no slot): the page says "left
        # out".
        return "dropped", None, judged
    if asked:
        return {"assembles": "repaired" if ok else "assembles", "failed": "flagged"}.get(k, k), None, judged
    return ("silent" if k == "failed" else k), None, judged


def _rewrites(e, repair) -> bool:
    """Does the line with `repair` mean other than the reader wrote: their slot holds something
    else, or an unwritten read slot gets a value (a sentinel)? Optional operands left out are
    `dropped`, not rewritten."""
    written = dict(e.get("written") or {})
    # A source the page carried to another slot by order is the reader's value, not a
    # rewrite.
    moves = [(f.get("slot"), f.get("moved")) for f in e.get("filled") or [] if f.get("moved")]
    if moves:
        was = {frm: written.get(frm) for _to, frm in moves}
        for _to, frm in moves:
            written.pop(frm, None)
        for to, frm in moves:
            if was.get(frm) is not None:
                written[to] = was[frm]
    reads = set(e.get("reads") or [])
    now = {slot: text for slot, text, _from in e.get("ops") or []}
    subs = (repair or {}).get("sub") or []
    for slot, text, *_ in subs:
        now[slot] = text
    for slot in (repair or {}).get("drop") or []:
        now.pop(slot, None)
    bare = lambda t: re.sub(r"\.reuse\b", "", str(t)).strip()  # noqa: E731
    if any(slot in now and bare(now[slot]) != bare(text) for slot, text in written.items()):
        return True
    if any(slot in reads and slot not in written for slot, *_ in subs):
        return True
    return any(f.get("sentinel") and f.get("slot") in reads and f.get("slot") not in written
               and f.get("slot") in now for f in e.get("filled") or [])


def _echo_key(line, slots, e):
    return (line, json.dumps(slots, sort_keys=True), json.dumps(e.get("kinds") or {}), json.dumps(sorted(e.get("reads") or [])))


_RW_SUB = {"P": "P5", "UP": "UP5", "R": "R200", "UR": "UR60"}


def _rw_reads_sentinel(SR, e, repair) -> list:
    """Atlas-filled sentinel slots that sass_rw says the head reads get unused registers and are re-
    classified (rwcheck.py)."""
    kinds = e.get("kinds") or {}
    subs = {s: t for s, t, *_ in (repair or {}).get("sub") or []}
    drops = set((repair or {}).get("drop") or [])
    ops = [[s, subs.get(s, t), f] for s, t, f in e.get("ops") or [] if s not in drops]
    head, out = e["head"], []
    for i, (slot, text, frm) in enumerate(ops):
        if frm != "sentinel" and slot not in subs:
            continue
        kind = kinds.get(slot)
        if kind not in _RW_SUB:
            continue
        texts = [x[1] for x in ops]
        texts[i] = ("!" if text.startswith("!") else "") + _RW_SUB[kind]
        try:
            rw = SR.classify(f"{head} {', '.join(texts)}", allow_guess=True)
        except Exception:
            continue
        if _RW_SUB[kind] in set(rw.reads):
            out.append(slot)
    return out


# One SM.
def _sweep_arch(arch: str, ops_filter, fast: bool, keep: int, viewer=None, rw_check=False,
                unsafe=False, plant=False) -> dict:
    import isa_atlas as IA
    import isa_atlas_forms as IAF
    import sass_assemble as SA

    t0 = time.time()
    sdir = _schemas_dir()
    inp = IA.inputs_from_dir(sdir, arch)
    index = IA.build_index(inp)
    names = [o["mnemonic"] for o in index["ops"]]
    if ops_filter:
        names = [n for n in names if n in ops_filter]
    elif fast:
        names = [n for n in names if n in FAST_OPS]
    docs: dict = collections.OrderedDict()

    def doc(op):
        if op in docs:
            docs.move_to_end(op)
            return docs[op]
        d = IA.build_op(inp, op) if op in inp.by_base else None
        docs[op] = d
        if len(docs) > 24:
            docs.popitem(last=False)
        return d

    # The lines that assemble: every combination's corpus examples.
    examples = collections.OrderedDict()
    for op in names:
        d = doc(op)
        for c in (d or {}).get("combos") or []:
            for e in c.get("examples") or []:
                examples.setdefault(e["sass"], op)
    asm = SA.SassAssembler(os.path.join(sdir, arch, "schema.json"))     # as the viewer page assembles
    base = _verdicts(asm, SA, list(examples))
    stats = collections.Counter()
    stats["examples"] = len(examples)
    jobs = collections.defaultdict(list)
    views: dict = {}
    for text, op in examples.items():
        v = base[text]
        if not isinstance(v, dict):
            stats["base_not_assembling"] += 1
            continue
        stats["base_assembles"] += 1
        try:
            r = IA.resolve(inp, text, context="listing", ic=f"{v['ic']:032x}", doc=doc,
                           index=index, views=views)
        except IA.ResolveError:
            stats["resolve_refused"] += 1
            continue
        t = r.get("target")
        if not t or t.get("op") != op:
            stats["resolve_elsewhere"] += 1
            continue
        jobs[op].append({"text": text, "r": r})
    # The atlas's picks, in node, over viewer/atlas.js.
    fd, jpath = tempfile.mkstemp(prefix=f"atlas_sweep_{arch}_", suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for op, items in jobs.items():
            f.write(json.dumps({"doc": doc(op), "items": items}) + "\n")
    try:
        with open(jpath) as fin:
            p = subprocess.run(["node", os.path.join(_HERE, "atlas_compose_sweep.mjs")], stdin=fin,
                               capture_output=True, text=True, check=False,
                               env={**os.environ, **({"ATLAS_SWEEP_VIEWER": viewer} if viewer else {}),
                                    **({"ATLAS_SWEEP_UNSAFE": "1"} if unsafe else {})})
    finally:
        os.unlink(jpath)
    if p.returncode:
        raise SystemExit(f"{arch}: tools/atlas_compose_sweep.mjs failed:\n{p.stderr[-4000:]}")
    items = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
    composed = [(it, e) for it in items for e in it["lines"]]
    if plant:
        # The positive control for silent lines: the first finished line, given an operand its
        # head has no slot for and presented as ready, as a page without its check would.
        e = next(e for _, e in composed if "line" in e and not e.get("unfinished"))
        e.update(line=e["line"] + ", R250, R251, R252, R253", checkable=False, ask=None, repairs=[])
    verdict = _verdicts(asm, SA, [t for _, e in composed if "line" in e for t in (e["line"], e.get("ask")) if t])
    # The page's repairs, tried only for a line it asks about that fails.
    retry = [r["line"] for _, e in composed if e.get("checkable") and "line" in e
             and _kind(SA, verdict[e["ask"]]) in ("failed", "refusal") for r in e.get("repairs") or []]
    verdict.update(_verdicts(asm, SA, retry))
    # The echo pass: assembled lines read back in the assembler's spelling (Atlas.echoDiff, in
    # node).
    def _norm(t):
        return re.sub(r"\s+", "", re.sub(r"\s*;\s*$", "", str(t)))
    echo_in, echo_ids = [], {}
    for _it, e in composed:
        if "error" in e or e.get("unfinished"):
            continue
        # The line judged: the asked line and its repairs, or the line as composed.
        base = {s_: t_ for s_, t_, _f in e.get("ops") or []}
        cands = ([(e.get("ask"), None)] + [(r["line"], r) for r in e.get("repairs") or [] if not r.get("show")]
                 if e.get("checkable") else [(e.get("line"), None)])
        for t, rep in cands:
            v = verdict.get(t)
            if not isinstance(v, dict) or not v.get("sass") or _norm(v["sass"]) == _norm(t):
                continue
            slots = dict(base)
            for s_, t_, *_ in (rep or {}).get("sub") or []:
                slots[s_] = t_
            for s_ in (rep or {}).get("drop") or []:
                slots.pop(s_, None)
            ek = _echo_key(t, slots, e)
            if ek in echo_ids:
                continue
            echo_ids[ek] = len(echo_in)
            echo_in.append({"id": len(echo_in), "line": t, "slots": slots, "canonical": v["sass"],
                            "kinds": e.get("kinds") or {}, "reads": e.get("reads") or []})
    echo_hand: dict = {}
    if echo_in:
        p2 = subprocess.run(["node", os.path.join(_HERE, "atlas_compose_sweep.mjs")],
                            input="\n".join(json.dumps(r) for r in echo_in), capture_output=True, text=True,
                            check=False, env={**os.environ, "ATLAS_SWEEP_ECHO": "1"})
        if p2.returncode:
            raise SystemExit(f"{arch}: the echo pass failed:\n{p2.stderr[-4000:]}")
        by_id = {r["id"]: r for r in (json.loads(ln) for ln in p2.stdout.splitlines() if ln.strip())}
        for ek, i in echo_ids.items():
            r = by_id.get(i) or {}
            t = ek[0]
            echo_hand[ek] = r
            if os.environ.get("ATLAS_SWEEP_ECHO_DUMP"):
                print(json.dumps({"line": t, "canonical": echo_in[i]["canonical"], **{k: r.get(k) for k in
                                  ("added", "moved", "fits", "hand", "otherwise")}}), file=sys.stderr)
            stats["echo_differs"] += 1
            stats["echo_hands_back" if r.get("hand") else "echo_otherwise" if r.get("otherwise")
                  else "echo_writes_only" if r.get("added") else "echo_spelling"] += 1

    def echo_for(e):
        """echo_of for one composition: its judged text -> the page's echo decision."""
        base = {s_: t_ for s_, t_, _f in e.get("ops") or []}

        def of(t):
            rep = None if t in (e.get("ask"), e.get("line")) else next(
                (r for r in e.get("repairs") or [] if r["line"] == t and not r.get("show")), None)
            slots = dict(base)
            for s_, t_, *_ in (rep or {}).get("sub") or []:
                slots[s_] = t_
            for s_ in (rep or {}).get("drop") or []:
                slots.pop(s_, None)
            return echo_hand.get(_echo_key(t, slots, e))
        return of
    SR = IAF.rw_module(arch, os.path.join(sdir, arch, "rw_synth.json.gz")) if rw_check else None
    if rw_check and SR is None:
        raise SystemExit(f"{arch}: --rw-check: tools/stall/sass_rw.py does not load")
    classes = collections.Counter()
    patterns = collections.Counter()
    causes = collections.Counter()  # "<class> <cause>": fill or host, +dropped, +hyp.
    by_pick: dict = {}
    samples: dict = {}

    def kind_of(t):
        return _kind(SA, verdict[t]) if t in verdict else None

    def cls_of(t):
        return type(verdict[t]).__name__ if t in verdict and not isinstance(verdict[t], dict) else None
    for it, e in composed:
        if "error" in e:
            stats["harness_errors"] += 1
            samples.setdefault(("harness", e["error"][:200]), (it["text"], e))
            continue
        cls, fill, judged = classify(e, kind_of, cls_of, echo_for(e))
        v = verdict.get(judged)
        rw_hit = []
        if rw_check and SR is not None and cls in ("assembles", "repaired", "dropped"):
            rep = next((r for r in e.get("repairs") or [] if r["line"] == judged), None)
            stats["rw_checked"] += 1
            rw_hit = _rw_reads_sentinel(SR, e, rep)
            if rw_hit:
                stats["rw_sentinel_reads"] += 1
                cls = "rewritten"
        if cls == "placeholder":
            if e.get("unfinished") and kind_of(e["line"]) == "assembles":
                stats["placeholder_assembles"] += 1
            if not e.get("unfinished"):
                stats["placeholder_from_check"] += 1
            stats[f"placeholder_{fill}"] += 1
            if fill in ("unfilled", "refused"):
                key = ("unfilled" if fill == "unfilled" else "ph-refused", it["op"], e["picks"][0].split()[0], "fill" + ("+hyp" if e.get("decl") else ""), _reason(v))
                patterns[key] += 1
                samples.setdefault(key, (it["text"], e, [judged] + list(getattr(v, "reasons", []))[:2]))
        classes[cls] += 1
        # A line counts once per kind of pick that leads to it.
        for kind in {pk.split()[0] for pk in e["picks"]}:
            by_pick.setdefault(kind, collections.Counter())[cls] += 1
        stats["picks"] += len(e["picks"])
        if e["line"].strip() != it["text"].strip():
            stats["changed"] += 1
        if cls in ("silent", "refusal", "infra", "flagged", "rewritten", "dropped"):
            fills_ = [x for x in e.get("filled") or [] if not x.get("sentinel")]
            cause = ("fill" if fills_ else "host") + ("+dropped" if e.get("dropped") else "") + ("+hyp" if e.get("decl") else "")
            what = (f"sass_rw: {e['head']} reads {', '.join(rw_hit)}" if rw_hit else
                    type(v).__name__ if cls == "refusal" else
                    f"{type(v).__name__}: {str(v)[:100]}" if cls == "infra" else _reason(v))
            key = (cls, it["op"], e["picks"][0].split()[0], cause, what)
            patterns[key] += 1
            causes[f"{cls} {cause}"] += 1
            samples.setdefault(key, (it["text"], e, list(getattr(v, "reasons", []))[:3]))
    total = sum(classes.values())
    top = []
    for key, n in patterns.most_common(keep):
        text, e, reasons = samples[key]
        top.append({"class": key[0], "op": key[1], "pick": key[2], "cause": key[3], "why": key[4], "n": n,
                    "example": {"read": text, "picks": e["picks"][:3], "head": e["head"], "form": e["form"],
                                "line": e["line"], "filled": e.get("filled"), "dropped": e.get("dropped"),
                                "reasons": reasons}})
    return {"arch": arch, "ops": len(names), "seconds": round(time.time() - t0, 1),
            "stats": dict(stats), "causes": dict(causes),
            "by_pick": {k: {c: v.get(c, 0) for c in CLASSES} for k, v in sorted(by_pick.items())}, "classes": {c: classes.get(c, 0) for c in CLASSES}, "total": total,
            "rates": {c: (classes.get(c, 0) / total if total else 0.0) for c in CLASSES}, "top": top}


# Report.
def _print(res: dict) -> None:
    c, n = res["classes"], res["total"]
    pct = lambda k: f"{100 * c[k] / n:5.2f}%" if n else "  -  "  # noqa: E731
    s = res["stats"]
    print(f"{res['arch']:8s} ops {res['ops']:4d}  read {s.get('base_assembles', 0):5d}/{s.get('examples', 0):5d}"
          f"  lines {n:7d}  assembles {pct('assembles')}  repaired {pct('repaired')}  dropped {pct('dropped')}"
          f"  placeholder {pct('placeholder')}  refusal {pct('refusal')}  flagged {pct('flagged')}"
          f"  silent {pct('silent')} ({c['silent']})  rewritten {c['rewritten']}  infra {c['infra']}  [{res['seconds']} s]")
    if s.get("echo_differs"):
        print(f"         the assembler's spelling differs for {s['echo_differs']} lines that assembled: "
              f"{s.get('echo_hands_back', 0)} put a value in a slot handed back, {s.get('echo_otherwise', 0)} read otherwise, "
              f"{s.get('echo_writes_only', 0)} put one only in a slot written to, {s.get('echo_spelling', 0)} spelling only")
    if s.get("rw_checked"):
        print(f"         sass_rw: {s['rw_checked']} ready lines checked, {s.get('rw_sentinel_reads', 0)} with a sentinel in a slot the head reads")
    if c["placeholder"]:
        print(f"         placeholders fillable {s.get('placeholder_fillable', 0)}/{c['placeholder']}"
              f"  refused once filled {s.get('placeholder_refused', 0)}"
              f"  (assembling as written: {s.get('placeholder_assembles', 0)})")
    for t in res["top"]:
        x = t["example"]
        print(f"    {t['n']:6d} {t['class']:8s} {t['op']:10s} {t['pick']:5s} {t['cause']:13s} {t['why']}")
        print(f"           {x['read']}  ->  {x['line']}   [{x['head']} {x['form']}; {', '.join(x['picks'])}]")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", action="append", help="an SM (repeatable); default: the fleet")
    ap.add_argument("--ops", help="comma-separated mnemonics (default: every op)")
    ap.add_argument("--fast", action="store_true",
                    help=f"a few common ops ({', '.join(FAST_OPS)}) on {FAST_ARCH} unless --arch names others")
    ap.add_argument("--top", type=int, default=12, help="failing patterns listed per SM")
    ap.add_argument("--json", metavar="PATH", help="write every SM's result here")
    ap.add_argument("--viewer", metavar="DIR",
                    help="judge another copy of viewer/ (atlas.js, inline_copy.js), e.g. the one before a change")
    ap.add_argument("--rw-check", action="store_true",
                    help="also ask sass_rw whether a ready line's atlas-filled sentinel sits in a slot the head reads "
                         "(an independent register reading; such a line counts as rewritten)")
    ap.add_argument("--unsafe-repairs", action="store_true",
                    help="positive control: the page with its never-rewrite-the-reader repair guard off (rewritten > 0)")
    ap.add_argument("--plant-silent", action="store_true",
                    help="positive control: one finished line made unassemblable and shown as ready (silent > 0)")
    ap.add_argument("--min-mem-gb", type=float, default=0.0,
                    help="wait before each SM until MemAvailable reaches this")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    ops = {x.strip().upper() for x in a.ops.split(",")} if a.ops else None
    if a.one:
        json.dump(_sweep_arch(a.arch[0], ops, a.fast, a.top, a.viewer, a.rw_check, a.unsafe_repairs,
                              a.plant_silent), sys.stdout)
        return 0
    archs = a.arch or ([FAST_ARCH] if a.fast else list(ALL_ARCHS))
    results = []
    for arch in archs:
        while _mem_available_gb() < a.min_mem_gb:
            print(f"{arch}: waiting for {a.min_mem_gb} GB available "
                  f"({_mem_available_gb():.1f} GB now)", file=sys.stderr, flush=True)
            time.sleep(30)
        cmd = [sys.executable, os.path.abspath(__file__), "--one", "--arch", arch, "--top", str(a.top)]
        if a.ops:
            cmd += ["--ops", a.ops]
        if a.fast:
            cmd.append("--fast")
        if a.viewer:
            cmd += ["--viewer", os.path.abspath(a.viewer)]
        cmd += (["--rw-check"] if a.rw_check else []) + (["--unsafe-repairs"] if a.unsafe_repairs else [])
        cmd += ["--plant-silent"] if a.plant_silent else []
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if os.environ.get("ATLAS_SWEEP_ECHO_DUMP") and p.stderr:
            sys.stderr.write(p.stderr)
        if p.returncode:
            print(f"{arch}: sweep failed\n{p.stderr[-4000:]}", file=sys.stderr)
            return 2
        res = json.loads(p.stdout)
        results.append(res)
        _print(res)
        sys.stdout.flush()
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)
    # A silent line is the bug; an unjudged one proved nothing.
    if any(r["classes"]["silent"] or r["classes"]["rewritten"] for r in results):
        return 1
    return 3 if any(r["classes"]["infra"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
