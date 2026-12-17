"""Random synthetic cases for the composer's differential fuzzer (studio/kerneltools/docs/COMPOSE_FUZZ.md).

A case is a shell, a runtime, one or more template units of random components, a compose spec whose programs
call them, a reference kernel that runs the same programs in CUDA over the same functions (nvcc and ptxas link
it; no composer), and an arena of seeded bytes that both kernels read and write. ``choose(seed)`` draws every
choice into a plain dict and ``render(choices)`` turns it into files, so the minimizer can drop choices and render
again: each feature carries its own seed, so dropping one leaves the others' code as it was.

Every component keeps the composer's contract (SASS_COMPOSE.md section 3) and is deterministic. Its float math uses
the explicitly rounded intrinsics, so no contraction can differ between two compiles. It reads only the arena's
seeded bytes or what its own CTA (or warp) wrote before it, the latter through coherent loads only, and its shared
memory is written before it is read, behind a barrier. A barrier is reached by every thread of the call or none, a
full-mask collective only where the whole warp is. So the composed kernel and the reference must leave the arena
equal, bit for bit, and every component runs: each dispatch entry has a record that calls it.

The programs: warpgroups 0-2 run ``main`` (an optional call of an init component, then a loop over the CTA's
records: the runtime's pre, an exit_if, a dispatch on the record's selector with optional ``others``, the
runtime's post), and warpgroup 3 runs ``wg3`` (each warp its own queue, through per_warp exit_if and dispatch),
or nothing.
"""
from __future__ import annotations

import json
import random
import struct

ARCH = "sm_100a"
#: (main's registers, warpgroup 3's): 384 * main + 128 * wg3 = 65,536, the whole register file at 512 threads
CAPS = [(160, 32), (152, 56), (144, 80), (136, 104)]
GLUE_BAR = 15                    # the runtime's named barrier; components' features take 1 to 13
CCALL_BAR = 14                   # every thread of a call meets here before a component calls another
MAIN_THREADS = 384
SMEM_MAIN = 1024                 # components' shared memory starts after the 1 KiB header
SMEM_MAIN_SIZE = 24 * 1024       # main's components' region
SMEM_WARP = 512                  # each warpgroup-3 warp's own region, after main's
SMEM_BYTES = SMEM_MAIN + SMEM_MAIN_SIZE + 4 * SMEM_WARP
#: the rendering's version: 2 renders switches as jump tables and adds LDG.128 and STG; 3 reads non-coherently
#: (__ldg) only what no kernel writes, and gives every dispatch entry a record that runs it; 4 folds a call's last
#: word into what its slot holds (the STG's value, when the call made one) rather than writing over it; 5 folds
#: every store of a slot word (each __stcg, a caller's words over its callee's) into what the word holds, meets
#: after the init call before the first record moves the header, and gives each warpgroup-3 warp its own init
#: params, so a template kernel's warpgroup-3 calls read defined params (gpu.py runs template kernels)
VERSION = 5
SLOT = 8                         # words each thread reads and writes per call
#: every store of a slot word writes ``word * MIX + value``: MIX is odd, so the new word is a bijection of the old
#: one, and each value stored there reaches the arena, whatever is stored after it
MIX = "0x01000193u"
REC = 32                         # bytes in a record: params, sel, task, lo, hi, 3 pad
PARAMS = 32                      # bytes in a params block: in, out, out2, iters, mode, salt, k0, k1
FULL = "0xffffffffu"

# -- choosing ---------------------------------------------------------------------------------------------------

#: top-level features by kind of component, with weights. "cta": called by threads [lo, hi) of main, may use named
#: barriers; "other": main's threads outside the range; "warp" and "wother": warpgroup 3, one warp at a time.
TOP = {"imath": 3, "fmath": 3, "select": 2, "branch": 2, "ubranch": 1, "loop": 2, "uloop": 1, "shfl": 2,
       "vote": 1, "match": 1, "redux": 1, "pshfl": 1, "smem": 2, "arrive": 1, "atom": 1, "mbar": 0.5,
       "wsmem": 1, "local": 1, "lwin": 0.5, "call": 2, "pressure": 0.7, "switch": 1, "const": 1, "ldg": 1,
       "mufu": 1, "fdiv": 0.3}
#: what a divergent body may hold: no collective and no barrier
NESTED = {"imath": 3, "fmath": 3, "select": 2, "branch": 1, "loop": 1, "local": 1, "call": 1, "switch": 1,
          "const": 1, "ldg": 1, "mufu": 1}
CTA_ONLY = {"smem", "arrive", "atom", "mbar"}         # need every thread of the call at a named barrier
#: ways a component or its template breaks the contract (SASS_COMPOSE.md section 3), each one the composer refuses
BREAKERS = ["ctaid", "blockdim", "griddim", "exit", "static_smem", "onesite"]
WARP_ONLY = {"wsmem"}                                 # a warp's own shared region (warpgroup 3)
BODIES = {"branch", "ubranch", "loop", "uloop", "call"}


def _pick(r, weights, allowed):
    names = [k for k in weights if k in allowed]
    return r.choices(names, [weights[k] for k in names])[0]


def choose_feature(r, kind, depth, converged, top, helper=False):
    """One feature and the features of its bodies. ``converged``: the whole warp runs here; ``top``: every thread
    of the call does; ``helper``: inside a static helper, which sees no thread index of its component."""
    allowed = set(TOP if converged else NESTED)
    if kind != "cta" or not top:
        allowed -= CTA_ONLY
    if kind not in ("warp", "wother") or helper:
        allowed -= WARP_ONLY
    if kind in ("warp", "wother"):
        allowed -= {"pressure"}     # ptxas fails (C7600) to fit it after a setmaxnreg.dec rather than spill
    if depth >= 2:
        allowed -= BODIES
    f = {"f": _pick(r, TOP if converged else NESTED, allowed), "s": r.getrandbits(32)}
    if f["f"] in BODIES:
        inner_converged = converged and f["f"] in ("ubranch", "uloop", "call")
        inner_top = top and f["f"] == "ubranch"
        inner_helper = helper or f["f"] == "call"
        f["kids"] = [choose_feature(r, kind, depth + 1, inner_converged, inner_top, inner_helper)
                     for _ in range(r.randint(1, 3))]
        if f["f"] == "branch":
            f["else"] = [choose_feature(r, kind, depth + 1, False, False, inner_helper) for _ in range(r.randint(0, 2))]
    return f


def choose_comp(seed, i, kind):
    r = random.Random(f"{seed}/comp{i}")
    return {"name": f"fz_c{i}", "kind": kind, "nu": r.randint(3, 8), "nf": r.randint(2, 6),
            "feats": [choose_feature(r, kind, 0, True, True) for _ in range(r.randint(2, 7))]}


def _header(r) -> dict:
    """Random shared-header offsets, each word aligned, none overlapping, all in the first 1 KiB."""
    sizes = {"arg": 8, "plan": 8, "base": 8, "threads": 8, "wthreads": 8, "sel": 4, "task": 4, "cta": 4,
             "cursor": 4, "warg": 32, "wtask": 16, "wcursor": 16}
    stride = r.choice([4, 8, 16, 32])
    sizes["wsel"] = 16 * stride                        # the composer reads wsel + stride * warp, warps 0 to 15
    order = list(sizes)
    r.shuffle(order)
    hdr, at = {"wstride": stride}, 0
    for k in order:
        align = 8 if sizes[k] >= 8 else 4
        at = -(-(at + 4 * r.randint(0, 3)) // align) * align
        hdr[k] = at
        at += sizes[k]
    assert at <= 1008, hdr     # the templates' never-taken test reads bytes 1016-1023
    return hdr


def _selector(r, taken):
    while True:
        s = r.choice([r.randint(0, 12), r.getrandbits(32), 0x80000000 + r.randint(0, 9), r.randint(13, 300)])
        if s not in taken:
            return s


def choose(seed: int) -> dict:
    r = random.Random(seed)
    cap, cap3 = r.choice(CAPS)
    hdr = _header(r)
    end = r.choice([0xffffffff, 0xffffffff, 0, r.getrandbits(32)])
    comps, n = [], 0

    def new(kind):
        nonlocal n
        comps.append(choose_comp(seed, n, kind))
        n += 1
        return n - 1

    taken = {end}
    table = {}
    for _ in range(r.randint(1, 6)):
        sel = _selector(r, taken)
        taken.add(sel)
        table[sel] = new("cta") if not table or r.random() < 0.8 else r.choice(list(table.values()))
    main = {"init": new("cta") if r.random() < 0.3 else None, "table": table,
            "others": new("other") if r.random() < 0.35 else None, "unknown": _selector(r, taken)}
    wg3 = None
    if r.random() < 0.55:
        wtable = {}
        for _ in range(r.randint(1, 4)):
            sel = _selector(r, taken | set(wtable))
            wtable[sel] = new("warp")
        lo = 384 + 32 * r.choice([0, 0, 0, 1])
        hi = max(512 - 32 * r.choice([0, 0, 0, 1]), lo + 32)
        others = new("wother") if r.random() < 0.35 else None
        if others is not None and (lo, hi) == (384, 512):
            hi = 480        # others runs only in the warps outside [lo, hi)
        wg3 = {"table": wtable, "others": others, "lo": lo, "hi": hi}
    # template units: main's and warpgroup 3's components apart, since their templates run them at other caps
    units = []
    for side in (("cta", "other"), ("warp", "wother")):
        idx = [i for i, c in enumerate(comps) if c["kind"] in side]
        r.shuffle(idx)
        while idx:
            # ptxas fails (C7600) on a template that calls two functions after a setmaxnreg.dec, whatever the cap
            k = r.randint(1, min(3, len(idx))) if side[0] == "cta" else 1
            units.append({"comps": sorted(idx[:k]), "form": r.choice(["never", "call2"])})
            idx = idx[k:]
    # a component that calls another of its unit (both are dispatched too): the higher index calls the lower
    for unit in units:
        cta = [i for i in unit["comps"] if comps[i]["kind"] == "cta"]
        if len(cta) >= 2 and r.random() < 0.3:
            comps[max(cta)]["ccall"] = comps[min(cta)]["name"]
    # a component or template that breaks the contract on purpose: the composer must refuse it by name
    if r.random() < 0.1:
        what = r.choice(BREAKERS)
        comps[r.choice(sorted(set(table.values())))]["breaker"] = what
    main["exit2"] = r.randint(0, 7) if r.random() < 0.2 else None
    ctas = r.randint(1, 3)
    records = [[_record(r, r.choice(list(table)) if r.random() < 0.85 else main["unknown"], k, *_threads(r))
                for k in range(r.randint(1, 6))] for _ in range(ctas)]
    wrecords = [[[_record(r, r.choice(list(wg3["table"])) if r.random() < 0.9 else main["unknown"], k)
                  for k in range(r.randint(0, 4))] for _ in range(4)] for _ in range(ctas)] if wg3 else []
    c = {"seed": seed, "cap": cap, "cap3": cap3, "spec_cap": cap - 8 * (r.random() < 0.06),
         "hdr": hdr, "end": end, "comps": comps, "main": main, "wg3": wg3, "units": units,
         "ctas": ctas, "records": records, "wrecords": wrecords, "init_params": _params(r)}
    _cover(r, c)
    return c


def _params(r) -> dict:
    return {"iters": r.randint(0, 5), "mode": r.getrandbits(32), "salt": r.getrandbits(32),
            "k0": r.getrandbits(32), "k1": r.getrandbits(32)}


def _threads(r, outside=False) -> tuple[int, int]:
    """A record's thread range [lo, hi) of main's 384, whole warps; ``outside``: one that leaves some out."""
    lo = 32 * r.randint(int(outside), 11)
    return lo, 32 * r.randint(lo // 32 + 1, 12)


def _record(r, sel, k, lo=0, hi=0, task=None) -> dict:
    """Record ``k`` of a queue: its selector, threads, task and params, its input an earlier record's output
    (``chain``) or seeded bytes (-1)."""
    return {"sel": sel, "lo": lo, "hi": hi, "task": r.randint(0, 7) if task is None else task, **_params(r),
            "chain": r.randint(-1, k - 1) if k and r.random() < 0.4 else -1}


def _cover(r, c) -> None:
    """Give each dispatch entry no record runs a record that does, first in a random queue, where no exit_if has
    ended the queue yet: a component no record runs is one the GPU never checks."""
    m, w3 = c["main"], c["wg3"]
    tasks = [t for t in range(8) if t != m["exit2"]]   # a record whose task is exit2 ends its CTA's queue
    have = {entry for _, entry in runs(c)}

    def first(rows, rec):        # a record put first moves every chain into its queue up one
        for x in rows:
            x["chain"] += x["chain"] >= 0
        rows.insert(0, rec)
    for sel in m["table"]:
        if f"main {sel}" not in have:
            first(r.choice(c["records"]), _record(r, sel, 0, *_threads(r), task=r.choice(tasks)))
    if m["others"] is not None and "main others" not in have:
        sel = r.choice(list(m["table"]))
        first(r.choice(c["records"]), _record(r, sel, 0, *_threads(r, outside=True), task=r.choice(tasks)))
    if w3:
        inside = [w for w in range(4) if w3["lo"] <= MAIN_THREADS + 32 * w < w3["hi"]]
        for sel in w3["table"]:
            if f"wg3 {sel}" not in have:
                first(r.choice(c["wrecords"])[r.choice(inside)], _record(r, sel, 0))
        if w3["others"] is not None and "wg3 others" not in have:
            outside = [w for w in range(4) if w not in inside]
            first(r.choice(c["wrecords"])[r.choice(outside)], _record(r, r.choice(list(w3["table"])), 0))


def runs(c) -> list[tuple[str, str]]:
    """``(region, entry)`` for each call the reference's programs make: the region of the arena the call writes
    (a record's ``out`` or, for ``others``, ``out2``) and its dispatch entry (``init``, ``main <selector>``,
    ``main others``, ``wg3 <selector>`` or ``wg3 others``). A selector no table holds runs nothing in the record's
    range, and a CTA's queue ends after the record whose task is exit2."""
    m, w3 = c["main"], c["wg3"]
    sels = {int(s) for s in m["table"]}         # a case.json read back keys its tables by strings
    out = []
    for cta, rows in enumerate(c["records"]):
        if m["init"] is not None:
            out.append((f"cta{cta}.init.out", "init"))
        for k, rec in enumerate(rows):
            if rec["sel"] in sels:
                out.append((f"cta{cta}.rec{k}.out", f"main {rec['sel']}"))
            if m["others"] is not None and (rec["lo"] > 0 or rec["hi"] < MAIN_THREADS):
                out.append((f"cta{cta}.rec{k}.out2", "main others"))
            if rec["task"] == m.get("exit2"):
                break
    wsels = {int(s) for s in w3["table"]} if w3 else set()
    for cta, per in enumerate(c["wrecords"]):
        for w, rows in enumerate(per):
            inside = w3["lo"] <= MAIN_THREADS + 32 * w < w3["hi"]
            for k, rec in enumerate(rows):
                if inside and rec["sel"] in wsels:
                    out.append((f"cta{cta}.w{w}.rec{k}.out", f"wg3 {rec['sel']}"))
                elif not inside and w3["others"] is not None:
                    out.append((f"cta{cta}.w{w}.rec{k}.out2", "wg3 others"))
    return out


# -- rendering a component ----------------------------------------------------------------------------------------

class Scope:
    """The variables a feature may use and where it runs: ``u`` and ``f`` name the uint32 and float values in
    scope; ``converged``: the whole warp runs here; ``top``: every thread of the call does (named barriers);
    ``kind``: the component's kind; ``helpers`` collects the static functions a feature adds; ``ids`` hands out
    unique suffixes; ``smem``: the next free byte of the component's shared region; ``helper``: in a helper's body."""

    def __init__(self, comp, unit_k):
        self.comp, self.kind, self.unit_k = comp, comp["kind"], unit_k
        self.u = [f"u{i}" for i in range(comp["nu"])]
        self.f = [f"f{i}" for i in range(comp["nf"])]
        self.converged, self.top, self.helpers, self.n_ids, self.smem, self.bar = True, True, [], 0, 0, 1
        self.helper = False      # in a helper's body, which has no ``out``

    def id(self):
        self.n_ids += 1
        return f"{self.comp['name']}_{self.n_ids}"


def _c(r):
    return f"0x{r.getrandbits(32):08x}u"


def _fc(r):
    return f"{r.choice([0.5, 0.999, 1.25, -0.75, 3.0, 0.001, 7.5, -2.0])!r}f"


def _ux(r, s):
    """A random uint32 expression over the scope's values."""
    a, b, c = (r.choice(s.u) for _ in range(3))
    sh = r.randint(1, 31)
    return r.choice([
        f"{a} * {_c(r)} + {b}", f"({a} ^ ({b} >> {sh})) + {_c(r)}", f"__funnelshift_l({a}, {b}, {c})",
        f"__umulhi({a}, {b} | 1u)", f"(uint32_t)__popc({a}) + (uint32_t)__clz({b} | 1u)", f"__brev({a}) ^ {b}",
        f"__byte_perm({a}, {b}, 0x{r.getrandbits(16):04x})", f"min({a}, {b}) + max({c}, {_c(r)})",
        f"{a} / ({b} | 1u)", f"__usad({a}, {b}, {c})", f"({a} & 0xffffu) * ({b} >> 16)", f"{a} - ({b} << {sh})",
        f"{a} % (({b} & 0xffu) + 1u)", f"(uint32_t)__ffs({a}) * {b}", f"__vabsdiffu4({a}, {b})"])


def _fx(r, s):
    a, b, c = (r.choice(s.f) for _ in range(3))
    return r.choice([
        f"__fmaf_rn({a}, {b}, {c})", f"__fadd_rn({a}, {_fc(r)})", f"__fmul_rn({a}, {b})", f"fminf({a}, {b})",
        f"fmaxf({a}, {_fc(r)})", f"__fsub_rn({a}, {b})", f"fabsf({a})", f"__fmaf_rn({a}, {_fc(r)}, {b})",
        f"__uint2float_rn({r.choice(s.u)} & 0xffffffu)",
        f"__int_as_float(({r.choice(s.u)} & 0x3fffffffu) | 0x3f000000u)"])


def feature(f, s, depth=1) -> list[str]:
    """The lines of one feature, indented for ``depth``."""
    r = random.Random(f["s"])
    ind = "  " * depth
    k = f["f"]
    u, fl = s.u, s.f
    pu = lambda: r.choice(u)                                 # noqa: E731
    pf = lambda: r.choice(fl)                                # noqa: E731
    if k == "imath":
        return [f"{ind}{pu()} = {_ux(r, s)};" for _ in range(r.randint(2, 5))]
    if k == "fmath":
        return [f"{ind}{pf()} = {_fx(r, s)};" for _ in range(r.randint(2, 5))] + \
               [f"{ind}{pu()} ^= __float_as_uint({pf()});"]
    if k == "select":
        return [f"{ind}{pu()} = ({pu()} > {pu()}) ? {pu()} : {pu()} + 1u;",
                f"{ind}{pf()} = ({pf()} < {pf()}) ? {pf()} : {_fx(r, s)};"]
    if k == "mufu":
        a = pf()
        fn = r.choice(["__expf", "__sinf", "__cosf", "__log2f", "rsqrtf", "__saturatef", "__frcp_rn", "exp2f"])
        clamp = f"fminf(fabsf({a}), 8.0f) + 0.125f" if fn in ("__log2f", "rsqrtf", "__frcp_rn") else f"fminf({a}, 8.0f)"
        return [f"{ind}{pf()} = {fn}({clamp});"]
    if k == "fdiv":
        return [f"{ind}{pf()} = {r.choice(['__fdiv_rn', '__fdividef'])}({pf()}, fabsf({pf()}) + 1.0f);",
                f"{ind}{pf()} = __fsqrt_rn(fabsf({pf()}));"]
    if k == "branch":
        cond = r.choice([f"((lane ^ {pu()}) & {1 << r.randint(0, 4)}u) != 0u", f"(lane & {r.randint(1, 31)}u) == "
                         f"{r.randint(0, 3)}u", f"({pu()} & 3u) == 1u", f"lane < {r.randint(1, 31)}u"])
        out = [f"{ind}if ({cond}) {{"] + body(f["kids"], s, depth + 1, converged=False, top=False)
        if f.get("else"):
            out += [f"{ind}}} else {{"] + body(f["else"], s, depth + 1, converged=False, top=False)
        return out + [f"{ind}}}"]
    if k == "ubranch":
        return [f"{ind}if ((p->mode >> {r.randint(0, 31)}) & 1u) {{"] + body(f["kids"], s, depth + 1) + [f"{ind}}}"]
    if k in ("loop", "uloop"):
        i = f"i{depth}"
        bound = f"(({pu()} & 3u) + {r.randint(0, 2)}u)" if k == "loop" else r.choice(
            ["p->iters", f"{r.randint(1, 4)}u", f"(fz_k{s.unit_k}[{r.randint(0, 15)}] & 3u)"])
        conv = dict(converged=False, top=False) if k == "loop" else dict(converged=s.converged, top=False)
        return [f"{ind}for (uint32_t {i} = 0; {i} < {bound}; {i}++) {{",
                f"{ind}  {pu()} += {i} * {_c(r)};"] + body(f["kids"], s, depth + 1, **conv) + [f"{ind}}}"]
    if k == "shfl":
        a, b = pu(), pu()
        op = r.choice([f"__shfl_sync({FULL}, {b}, (lane + {r.randint(1, 31)}u) & 31u)",
                       f"__shfl_xor_sync({FULL}, {b}, {1 << r.randint(0, 4)})",
                       f"__shfl_down_sync({FULL}, {b}, {r.randint(1, 16)}u, {r.choice([8, 16, 32])})",
                       f"__shfl_up_sync({FULL}, {b}, {r.randint(1, 16)}u)",
                       f"__float_as_uint(__shfl_xor_sync({FULL}, {pf()}, {1 << r.randint(0, 4)}))",
                       f"__shfl_sync({FULL}, {b}, {pu()} & 31u)"])
        return [f"{ind}{a} += {op};"]
    if k == "vote":
        return [f"{ind}{pu()} ^= __ballot_sync({FULL}, ({pu()} & {1 << r.randint(0, 5)}u) != 0u);",
                f"{ind}{pu()} += (uint32_t)__any_sync({FULL}, {pu()} > {pu()}) * 2u + "
                f"(uint32_t)__all_sync({FULL}, ({pu()} & 1u) != 0u);",
                f"{ind}{pu()} += (uint32_t)__popc(__ballot_sync({FULL}, {pf()} < {pf()}));"]
    if k == "match":
        out = [f"{ind}{pu()} ^= __match_any_sync({FULL}, {pu()} & {r.choice([1, 3, 7, 15])}u);"]
        if r.random() < 0.5:
            t = s.id()
            out += [f"{ind}{{ int pr_{t}; {pu()} += __match_all_sync({FULL}, {pu()} & 1u, &pr_{t}) + "
                    f"(uint32_t)pr_{t}; }}"]
        return out
    if k == "redux":
        op = r.choice(["__reduce_add_sync", "__reduce_min_sync", "__reduce_max_sync", "__reduce_and_sync",
                       "__reduce_or_sync", "__reduce_xor_sync"])
        return [f"{ind}{pu()} += {op}({FULL}, {pu()} & 0xffffu);"]
    if k == "pshfl":
        t = s.id()
        return [f"{ind}{{",
                f"{ind}  const bool c_{t} = ((lane ^ {pu()}) & {1 << r.randint(0, 4)}u) != 0u;",
                f"{ind}  const uint32_t m_{t} = __ballot_sync({FULL}, c_{t});",
                f"{ind}  if (c_{t}) {pu()} += __shfl_sync(m_{t}, {pu()}, __ffs(m_{t}) - 1);",
                f"{ind}}}"]
    if k in ("smem", "arrive", "atom", "mbar"):
        return _shared(k, r, s, ind)
    if k == "wsmem":
        t = s.id()
        return [f"{ind}{{",
                f"{ind}  volatile uint32_t* w_{t} = (volatile uint32_t*)(mkc_smem + {SMEM_MAIN + SMEM_MAIN_SIZE} + "
                f"{SMEM_WARP} * (warp - 12u));",
                f"{ind}  w_{t}[lane] = {pu()};", f"{ind}  __syncwarp();",
                f"{ind}  {pu()} ^= w_{t}[(lane + {r.randint(1, 31)}u) & 31u];", f"{ind}  __syncwarp();", f"{ind}}}"]
    if k == "local":
        t, n = s.id(), r.choice([8, 16, 32, 64])
        return [f"{ind}{{", f"{ind}  uint32_t a_{t}[{n}];",
                f"{ind}  for (uint32_t j = 0; j < {n}u; j++) a_{t}[j] = {pu()} + j * {_c(r)};",
                f"{ind}  a_{t}[{pu()} & {n - 1}u] ^= {pu()};",
                f"{ind}  {pu()} += a_{t}[{pu()} & {n - 1}u] + a_{t}[({pu()} >> 3) & {n - 1}u];", f"{ind}}}"]
    if k == "lwin":
        t, n = s.id(), r.choice([8, 16, 32])
        h = f"fz_hl_{t}"
        s.helpers.append(f"static __device__ __noinline__ uint32_t {h}(uint32_t* a, uint32_t k) {{\n"
                         f"  a[k & {n - 1}u] += k;\n"
                         f"  uint32_t x = 0;\n"
                         f"  for (uint32_t j = 0; j < {n}u; j++) x = x * 33u + a[(j + k) & {n - 1}u];\n"
                         f"  return x;\n}}\n")
        return [f"{ind}{{", f"{ind}  uint32_t a_{t}[{n}];",
                f"{ind}  for (uint32_t j = 0; j < {n}u; j++) a_{t}[j] = {pu()} ^ (j * {_c(r)});",
                f"{ind}  {pu()} += {h}(a_{t}, {pu()});", f"{ind}  {pu()} ^= a_{t}[{pu()} & {n - 1}u];", f"{ind}}}"]
    if k == "call":
        return _call(f, r, s, ind, depth)
    if k == "pressure":
        t, n = s.id(), r.choice([16, 48, 96, 136, 200])
        return [f"{ind}{{", f"{ind}  float v_{t}[{n}];",
                f"{ind}  #pragma unroll",
                f"{ind}  for (int j = 0; j < {n}; j++) v_{t}[j] = __fadd_rn({pf()}, (float)j);",
                f"{ind}  for (uint32_t it = 0; it < p->iters; it++) {{",
                f"{ind}    #pragma unroll",
                f"{ind}    for (int j = 0; j < {n}; j++) v_{t}[j] = __fmaf_rn(v_{t}[j], 0.999f, "
                f"__fmul_rn(v_{t}[(j + 1) % {n}], 0.001f));", f"{ind}  }}",
                f"{ind}  #pragma unroll", f"{ind}  for (int j = 0; j < {n}; j++) {pf()} = __fmaf_rn(v_{t}[j], "
                f"(float)(j % 7 + 1), {pf()});", f"{ind}}}"]
    if k == "switch":     # a different body per case, so ptxas builds a jump table (BRX over c[0x2]), not a select
        b, n = pu(), r.choice([8, 12])
        cases = [f"{ind}  case {j}: {pu()} = {_ux(r, s)}; break;" for j in range(n)]
        return [f"{ind}switch ({b} % {n}u) {{"] + cases + [f"{ind}  default: break;", f"{ind}}}"]
    if k == "const":
        return [f"{ind}{pu()} ^= fz_k{s.unit_k}[{pu()} & 15u];",
                f"{ind}{pu()} += fz_k{s.unit_k}[{r.randint(0, 15)}] * {pu()};"]
    if k == "ldg":
        # The input may be an earlier record's output, written in this launch, so it is read only through coherent
        # loads (plain and .cg): what a non-coherent load (__ldg, LDG.E.CONSTANT) of it returns is undefined. __ldg
        # reads the params, which no kernel writes. The __stcg (an STG) folds what its word holds, as every store does.
        words = MAIN_THREADS * SLOT if s.kind in ("cta", "other") else 32 * SLOT
        i = pu()
        q4 = r.choice([f"reinterpret_cast<const uint4*>(in_all)[{i} & {words // 8 - 1}u]",     # LD.E.128 (generic)
                       f"__ldcg(reinterpret_cast<const uint4*>(in_all) + ({i} & {words // 8 - 1}u))",
                       f"__ldg(reinterpret_cast<const uint4*>(p) + ({i} & 1u))"])
        return [f"{ind}{pu()} += __ldcg(in_all + ({pu()} & {words // 2 - 1}u));",
                f"{ind}{pu()} ^= __ldg(reinterpret_cast<const uint32_t*>(p) + ({pu()} & 7u));",
                f"{ind}{{ const uint4 q = {q4}; {pu()} ^= q.x + q.y * 3u + q.z * 5u + q.w * 7u; }}",
                *([] if s.helper else [f"{ind}__stcg(out + {SLOT - 1}, out[{SLOT - 1}] * {MIX} + {pu()});"])]
    raise ValueError(f"unknown feature {k}")


def _shared(k, r, s, ind) -> list[str]:
    """Shared memory between the call's threads, behind a named barrier of all of them (``n`` threads)."""
    t, at = s.id(), SMEM_MAIN + s.smem
    need = {"smem": MAIN_THREADS * 4, "arrive": MAIN_THREADS * 4}.get(k, 16)
    bars = {"atom": 2, "mbar": 0}.get(k, 1)
    if s.smem + need > SMEM_MAIN_SIZE or s.bar + bars > CCALL_BAR:
        return []          # no room left: a barrier id reused could meet a warp that only arrived at it
    bar = s.bar
    nbar = f"asm volatile(\"bar.sync %0, %1;\" :: \"r\"({bar}), \"r\"(n) : \"memory\");"
    s.smem += need
    s.bar += bars
    if k == "smem":
        return [f"{ind}{{", f"{ind}  volatile uint32_t* s_{t} = (volatile uint32_t*)(mkc_smem + {at});",
                f"{ind}  s_{t}[t] = {r.choice(s.u)};", f"{ind}  {nbar}",
                f"{ind}  {{ const uint32_t o = t + {r.randint(1, 31)}u; "
                f"{r.choice(s.u)} ^= s_{t}[o < n ? o : o - n]; }}",
                f"{ind}}}"]
    if k == "arrive":   # the even warps write and arrive, the odd ones wait and read; a call of one warp syncs
        arrive = f"asm volatile(\"bar.arrive %0, %1;\" :: \"r\"({bar}), \"r\"(n) : \"memory\");"
        return [f"{ind}{{", f"{ind}  volatile uint32_t* s_{t} = (volatile uint32_t*)(mkc_smem + {at});",
                f"{ind}  const uint32_t pw = t >> 5;",
                f"{ind}  if ((pw & 1u) == 0u || n == 32u) {{",
                f"{ind}    s_{t}[t] = {r.choice(s.u)};",
                f"{ind}    if (n == 32u) {{ {nbar} }} else {{ {arrive} }}",
                f"{ind}  }} else {{",
                f"{ind}    {nbar}",
                f"{ind}    {r.choice(s.u)} += s_{t}[t - 32u];",
                f"{ind}  }}", f"{ind}}}"]
    if k == "atom":
        bar2 = bar + 1
        nbar2 = nbar.replace(f"\"r\"({bar})", f"\"r\"({bar2})")
        return [f"{ind}{{", f"{ind}  uint32_t* s_{t} = (uint32_t*)(mkc_smem + {at});",
                f"{ind}  if (t == 0u) s_{t}[0] = 0u;", f"{ind}  {nbar}",
                f"{ind}  atomicAdd(s_{t}, {r.choice(s.u)} & 0xffffu);", f"{ind}  {nbar2}",
                f"{ind}  {r.choice(s.u)} ^= s_{t}[0];", f"{ind}}}"]
    if k == "mbar":    # an mbarrier round trip on thread 0 of the call, as probe_hi's
        return [f"{ind}if (t == 0u) {{",
                f"{ind}  const uint32_t mb = (uint32_t)__cvta_generic_to_shared(mkc_smem + {at});",
                f"{ind}  asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\" :: \"r\"(mb) : \"memory\");",
                f"{ind}  asm volatile(\"mbarrier.arrive.shared::cta.b64 _, [%0];\" :: \"r\"(mb) : \"memory\");",
                f"{ind}  uint32_t done = 0;",
                f"{ind}  while (!done) asm volatile(\"{{ .reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, "
                f"[%1], 0; selp.u32 %0, 1, 0, q; }}\" : \"=r\"(done) : \"r\"(mb) : \"memory\");",
                f"{ind}  asm volatile(\"mbarrier.inval.shared::cta.b64 [%0];\" :: \"r\"(mb) : \"memory\");",
                f"{ind}  {r.choice(s.u)} += done;", f"{ind}}}"]
    raise ValueError(k)


def _call(f, r, s, ind, depth) -> list[str]:
    """A static __noinline__ helper with arguments and a result, its body random features over its own values."""
    h = f"fz_h_{s.id()}"
    inner = Scope.__new__(Scope)
    inner.__dict__.update(s.__dict__)
    inner.u, inner.f = ["a", "b", "x0", "x1"], ["c", "y0"]
    inner.helpers, inner.helper = s.helpers, True
    lines = body(f["kids"], inner, 1, converged=s.converged, top=False)
    s.n_ids, s.smem, s.bar = inner.n_ids, inner.smem, inner.bar
    s.helpers.append(f"static __device__ __noinline__ uint32_t {h}(uint32_t a, uint32_t b, float c, uint32_t lane, "
                     f"const uint32_t* in_all, const fz_params* p) {{\n"
                     f"  uint32_t x0 = a * 0x9e3779b9u, x1 = b ^ 0x85ebca6bu;\n  float y0 = __fmul_rn(c, 0.5f);\n"
                     + "\n".join(lines) + "\n"
                     "  return a ^ b ^ x0 ^ (x1 * 3u) ^ __float_as_uint(c) ^ __float_as_uint(y0);\n}\n")
    return [f"{ind}{r.choice(s.u)} += {h}({r.choice(s.u)}, {r.choice(s.u)}, {r.choice(s.f)}, lane, in_all, p);"]


def body(feats, s, depth, converged=None, top=None) -> list[str]:
    saved = s.converged, s.top
    if converged is not None:
        s.converged, s.top = converged, top
    out = []
    for f in feats:
        out += feature(f, s, depth)
    s.converged, s.top = saved
    return out


def render_comp(comp, unit_k, hdr) -> tuple[str, str]:
    """``(helpers, function)``: one component's CUDA source."""
    s = Scope(comp, unit_k)
    kind = comp["kind"]
    if kind in ("cta", "other"):
        where = [f"  const fz_params* p = *(const fz_params* const volatile*)(mkc_smem + {hdr['arg']});",
                 f"  const uint32_t task = *(volatile uint32_t*)(mkc_smem + {hdr['task']});"]
        if kind == "cta":    # threads [lo, hi): t counts from lo
            where += [f"  const uint32_t lo = *(volatile uint32_t*)(mkc_smem + {hdr['threads']});",
                      f"  const uint32_t n = *(volatile uint32_t*)(mkc_smem + {hdr['threads'] + 4}) - lo;",
                      "  const uint32_t t = threadIdx.x - lo;", "  const uint32_t outw = p->out;"]
        else:                # main's threads outside the range: each its own slot of out2
            where += ["  const uint32_t t = threadIdx.x;", "  const uint32_t outw = p->out2;"]
    else:
        where = ["  const uint32_t w = (threadIdx.x >> 5) - 12u;",
                 f"  const fz_params* p = *(const fz_params* const volatile*)(mkc_smem + {hdr['warg']} + 8u * w);",
                 f"  const uint32_t task = *(volatile uint32_t*)(mkc_smem + {hdr['wtask']} + 4u * w);",
                 "  const uint32_t t = threadIdx.x & 31u;",
                 f"  const uint32_t outw = {'p->out' if kind == 'warp' else 'p->out2'};"]
    lines = body(comp["feats"], s, 1)
    nu, nf = comp["nu"], comp["nf"]
    src = [f"extern \"C\" __device__ __noinline__ void {comp['name']}() {{",
           f"  uint8_t* base = *(uint8_t* const volatile*)(mkc_smem + {hdr['base']});"] + where + [
           "  const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;", "  (void)warp;",
           "  const uint32_t* in_all = (const uint32_t*)(base + p->in);",
           f"  const uint32_t* in = in_all + t * {SLOT}u;",
           f"  uint32_t* out = (uint32_t*)(base + outw) + t * {SLOT}u;"]
    src += [f"  uint32_t u{i} = in[{i % SLOT}] ^ (task * {0x9e3779b1 + 2 * i}u) ^ p->salt;" for i in range(nu)]
    src += [f"  float f{i} = __fmul_rn(__uint2float_rn(in[{(i + 3) % SLOT}] & 0xffffu), {1.0 / (64 << i):.9g}f);"
            for i in range(nf)]
    src += lines
    src += _breaker(comp.get("breaker"), comp["name"])
    if comp.get("ccall"):     # the callee reads the same header and writes the same slots, which the words below fold
        src += [f'  asm volatile("bar.sync %0, %1;" :: "r"({CCALL_BAR}), "r"(n) : "memory");',
                f"  {comp['ccall']}();", "  u0 ^= out[0] + out[7] * 3u;"]
    # Each word folds what its slot holds (MIX), so every value stored there reaches the arena: an earlier __stcg's
    # (the ldg feature's, a callee's) and a callee's words. Written over, a wrong one went unseen (s718, s699). The
    # __stcg's asm clobbers memory, and a callee may write any word, so these loads are real ones.
    fold = " ^ ".join([f"u{i}" for i in range(nu)] + [f"__float_as_uint(f{i})" for i in range(nf)])
    src += [f"  out[{i}] = out[{i}] * {MIX} + u{i % nu} + __float_as_uint(f{i % nf}) * {2 * i + 1}u;"
            for i in range(SLOT - 1)]
    src += [f"  out[{SLOT - 1}] = out[{SLOT - 1}] * {MIX} + ({fold});", "}"]
    return "".join(s.helpers), "\n".join(src) + "\n"


def _breaker(what, name) -> list[str]:
    if what in ("ctaid", "blockdim", "griddim"):
        return [f"  u0 ^= {dict(ctaid='blockIdx', blockdim='blockDim', griddim='gridDim')[what]}.x;"]
    if what == "exit":    # never runs: no record's params hold both words
        return ['  if (p->mode == 0x9e3779b9u && p->salt == 0x7f4a7c15u) asm volatile("exit;");']
    if what == "static_smem":
        return [f"  __shared__ uint32_t st_{name}[{MAIN_THREADS}];", f"  st_{name}[t] = u1;", "  __syncwarp();",
                f"  u2 ^= st_{name}[t ^ 1u];"]
    return []


# -- rendering a case ---------------------------------------------------------------------------------------------

def _common(c) -> str:
    """What every translation unit of the case shares: the header's words, the plan, a params block."""
    h = c["hdr"]
    return f"""// Generated by kerneltools.compose.fuzz.gen from seed {c['seed']}. Do not edit.
#include <cstdint>
extern __shared__ __align__(1024) uint8_t mkc_smem[];
template <class T> static __device__ __forceinline__ volatile T& W(uint32_t at) {{
  return *reinterpret_cast<volatile T*>(mkc_smem + at);
}}
struct fz_plan {{ uint8_t* base; uint32_t recs, queue, wrecs, wqueue, init, nthreads; }};
struct fz_rec {{ uint32_t params, sel, task, lo, hi, pad[3]; }};
struct fz_params {{ uint32_t in, out, out2, iters, mode, salt, k0, k1; }};
#define H_ARG {h['arg']}
#define H_PLAN {h['plan']}
#define H_BASE {h['base']}
#define H_SEL {h['sel']}
#define H_TASK {h['task']}
#define H_THREADS {h['threads']}
#define H_CTA {h['cta']}
#define H_CURSOR {h['cursor']}
#define H_WARG {h['warg']}
#define H_WTASK {h['wtask']}
#define H_WSEL {h['wsel']}
#define H_WSTRIDE {h['wstride']}
#define H_WTHREADS {h['wthreads']}
#define H_WCURSOR {h['wcursor']}
#define FZ_END {c['end']}u
#define FZ_NEVER 0x600dcafeu
"""


def _enter(c) -> str:
    """The shell's (and the reference's and the templates') entry: the header from the plan, before any warp's
    program. Each warpgroup-3 warp's params are its own init params, which only a template kernel reads: the
    programs' fz_wpre moves them before any call."""
    w3 = c["wg3"] or {"lo": 512, "hi": 512}
    warps = (f"""    for (uint32_t w = 0; w < 4u; w++) {{
      W<uint8_t*>(H_WARG + 8 * w) = p.base + p.init + {PARAMS}u * ({c['ctas']}u + 4u * blockIdx.x + w);
      W<uint32_t>(H_WTASK + 4 * w) = 0u;
    }}
""" if c["wg3"] else "")
    return f"""  if (threadIdx.x == 0) {{
    W<const fz_plan*>(H_PLAN) = &p;
    W<uint8_t*>(H_BASE) = p.base;
    W<uint8_t*>(H_ARG) = p.base + p.init + {PARAMS}u * blockIdx.x;   // each CTA's own params: CTAs never share a slot
    W<uint32_t>(H_TASK) = 0u;
    W<uint32_t>(H_CTA) = blockIdx.x;
    W<uint32_t>(H_THREADS) = 0u;
    W<uint32_t>(H_THREADS + 4) = {MAIN_THREADS}u;
    W<uint32_t>(H_WTHREADS) = {w3['lo']}u;
    W<uint32_t>(H_WTHREADS + 4) = {w3['hi']}u;
    const uint32_t* queue = (const uint32_t*)(p.base + p.queue);
    const uint32_t* wqueue = (const uint32_t*)(p.base + p.wqueue);
    W<uint32_t>(H_CURSOR) = queue[blockIdx.x];
    for (uint32_t w = 0; w < 4u; w++) W<uint32_t>(H_WCURSOR + 4 * w) = wqueue[blockIdx.x * 4u + w];
{warps}  }}
  __syncthreads();
"""


RUNTIME = """
static __device__ __forceinline__ const fz_plan* plan() { return W<const fz_plan*>(H_PLAN); }
static __device__ __forceinline__ void glue_bar(uint32_t n) {
  __syncwarp();
  asm volatile("bar.sync %0, %1;" ::"r"(15), "r"(n) : "memory");
}
// Thread 0 takes the CTA's next record into the header, or marks the queue done; the CTA meets after it.
extern "C" __device__ __noinline__ void fz_pre() {
  const fz_plan* P = plan();
  if (threadIdx.x == 0) {
    uint8_t* base = P->base;
    const uint32_t i = W<uint32_t>(H_CURSOR), end = ((const uint32_t*)(base + P->queue))[W<uint32_t>(H_CTA) + 1];
    if (i < end) {
      const fz_rec r = ((const fz_rec*)(base + P->recs))[i];
      W<uint8_t*>(H_ARG) = base + r.params;
      W<uint32_t>(H_TASK) = r.task;
      W<uint32_t>(H_SEL) = r.sel;
      W<uint32_t>(H_THREADS) = r.lo;
      W<uint32_t>(H_THREADS + 4) = r.hi;
      W<uint32_t>(H_CURSOR) = i + 1;
    } else {
      W<uint32_t>(H_SEL) = FZ_END;
    }
  }
  glue_bar(P->nthreads);
}
// The CTA meets after a call, so the next fz_pre does not move the header under a running function.
extern "C" __device__ __noinline__ void fz_post() { glue_bar(plan()->nthreads); }
// Lane 0 of a warpgroup-3 warp takes that warp's next record into its own header words.
extern "C" __device__ __noinline__ void fz_wpre() {
  const fz_plan* P = plan();
  const uint32_t w = (threadIdx.x >> 5) - 12u;
  if ((threadIdx.x & 31u) == 0u) {
    uint8_t* base = P->base;
    const uint32_t q = W<uint32_t>(H_CTA) * 4u + w;
    const uint32_t i = W<uint32_t>(H_WCURSOR + 4 * w), end = ((const uint32_t*)(base + P->wqueue))[q + 1];
    if (i < end) {
      const fz_rec r = ((const fz_rec*)(base + P->wrecs))[i];
      W<uint8_t*>(H_WARG + 8 * w) = base + r.params;
      W<uint32_t>(H_WTASK + 4 * w) = r.task;
      W<uint32_t>(H_WSEL + H_WSTRIDE * (w + 12u)) = r.sel;
      W<uint32_t>(H_WCURSOR + 4 * w) = i + 1;
    } else {
      W<uint32_t>(H_WSEL + H_WSTRIDE * (w + 12u)) = FZ_END;
    }
  }
  __syncwarp();
}
"""


def _setmax(c, main: bool) -> str:
    return (f'asm volatile("setmaxnreg.inc.sync.aligned.u32 {c["cap"]};" ::: "memory");' if main else
            f'asm volatile("setmaxnreg.dec.sync.aligned.u32 {c["cap3"]};" ::: "memory");')


def _call2(fn) -> str:
    """Two call sites, on a shared word that never holds the key, so ptxas passes the return address."""
    return (f"  if (W<uint32_t>(1020) == FZ_NEVER) {{ {fn}(); W<uint32_t>(1016) = 1u; }} "
            f"else {{ {fn}(); W<uint32_t>(1016) = 2u; }}\n")


def _template(c, name, main_fns, wg3_fns, form, one=()) -> str:
    """A template kernel that calls each function from two sites, in the warps (and at the cap) it runs in.
    ``never``: first a site behind a kernel-param test that never holds, ending the kernel; ``call2``: two
    sites on a shared word (the fixtures' MKC_CALL2). The functions in ``one`` get one site (a breaker)."""
    out = [f'extern "C" __global__ void __launch_bounds__(512, 1) {name}(const __grid_constant__ fz_plan p) {{']
    if form == "never":
        for k, fn in enumerate(f for f in main_fns + wg3_fns if f not in one):
            out.append(f"  if (p.nthreads == FZ_NEVER + {k}u) {{ {_setmax(c, fn in main_fns)} {fn}(); return; }}")
    out.append(_enter(c))
    out.append(f"  if (threadIdx.x >= {MAIN_THREADS}) {{\n    {_setmax(c, False)}")
    out += [_call2(fn) if form == "call2" else f"  {fn}();\n" for fn in wg3_fns]
    out.append(f"    return;\n  }}\n  {_setmax(c, True)}")
    out += [_call2(fn) if form == "call2" and fn not in one else f"  {fn}();\n" for fn in main_fns]
    out.append("}")
    return "\n".join(out) + "\n"


def _consts(r, k) -> str:
    return (f"__constant__ uint32_t fz_k{k}[16] = {{" +
            ", ".join(f"0x{r.getrandbits(32):08x}u" for _ in range(16)) + "};\n")


def _dispatch_c(table, others, sel_expr, inside) -> str:
    cases = "".join(f"      case {sel}u: {fn}(); break;\n" for sel, fn in table)
    out = f"    if ({inside}) {{\n      switch ({sel_expr}) {{\n{cases}      default: break;\n      }}\n    }}"
    if others:
        out += f" else {{\n      {others}();\n    }}"
    return out + "\n"


def render(c: dict) -> dict:
    """Every file of the case: ``{name: text or bytes}``, with ``case.json`` (the choices) and ``launch.json``."""
    comps = c["comps"]
    names = {i: comps[i]["name"] for i in range(len(comps))}
    files, unit_src = {}, []
    for k, unit in enumerate(c["units"]):
        r = random.Random(f"{c['seed']}/unit{k}")
        helpers, fns = [], []
        for i in unit["comps"]:
            hsrc, fsrc = render_comp(comps[i], k, c["hdr"])
            helpers.append(hsrc)
            fns.append(fsrc)
        body = _consts(r, k) + "".join(helpers) + "".join(fns)
        unit_src.append(body)
        main_fns = [names[i] for i in unit["comps"] if comps[i]["kind"] in ("cta", "other")]
        wg3_fns = [names[i] for i in unit["comps"] if comps[i]["kind"] in ("warp", "wother")]
        one = [names[i] for i in unit["comps"] if comps[i].get("breaker") == "onesite"]
        files[f"u{k}.cu"] = _common(c) + body + _template(c, "fz_t", main_fns, wg3_fns, unit["form"], one)
    rt = _template(c, "fz_rt", ["fz_pre", "fz_post"], ["fz_wpre"], "call2")
    files["runtime.cu"] = _common(c) + RUNTIME + rt
    files["shell.cu"] = _common(c) + f"""
// Placeholders, never run as written: the fence is an effect ptxas must keep, so it keeps the call.
extern "C" __device__ __noinline__ void mkc_program_main() {{ asm volatile("membar.cta;" ::: "memory"); }}
extern "C" __device__ __noinline__ void mkc_program_wg3() {{ asm volatile("membar.cta;" ::: "memory"); }}
extern "C" __global__ void __launch_bounds__(512, 1) fz_main(const __grid_constant__ fz_plan p) {{
{_enter(c)}  if (threadIdx.x >= {MAIN_THREADS}) {{
    {_setmax(c, False)}
    mkc_program_wg3();
    return;
  }}
  {_setmax(c, True)}
  mkc_program_main();
}}
"""
    # the reference: the same units, each its own relocatable translation unit, linked by nvlink (run.build).
    # A whole-program build of them all took ptxas over 120 s and 3.5 GB, or failed (C7600), on most cases.
    decls = "".join(f'extern "C" __device__ void {n}();\n' for n in names.values())
    files["ref_main.cu"] = _common(c) + RUNTIME + decls + _reference(c, names)
    for k, body in enumerate(unit_src):
        files[f"ref_u{k}.cu"] = _common(c) + body
    files["spec.json"] = json.dumps(_spec(c, names), indent=1)
    arena, launch = _arena(c)
    files["arena.bin"] = arena
    files["launch.json"] = json.dumps(launch, indent=1)
    files["case.json"] = json.dumps(c, indent=1)
    return files


def _reference(c, names) -> str:
    """The same programs in CUDA, over the same functions: what nvcc and ptxas make of them, no composer."""
    m, w3 = c["main"], c["wg3"]
    table = sorted((sel, names[i]) for sel, i in m["table"].items())
    out = ['extern "C" __global__ void __launch_bounds__(512, 1) fz_ref(const __grid_constant__ fz_plan p) {',
           _enter(c), f"  if (threadIdx.x >= {MAIN_THREADS}) {{", f"    {_setmax(c, False)}"]
    if w3:
        wt = sorted((sel, names[i]) for sel, i in w3["table"].items())
        others = names[w3["others"]] if w3["others"] is not None else None
        out += ["    for (;;) {", "      fz_wpre();",
                "      const uint32_t sel = W<uint32_t>(H_WSEL + H_WSTRIDE * (threadIdx.x >> 5));",
                "      if (sel == FZ_END) break;",
                "      const uint32_t lo = W<uint32_t>(H_WTHREADS), hi = W<uint32_t>(H_WTHREADS + 4);",
                _dispatch_c(wt, others, "sel", "lo <= threadIdx.x && threadIdx.x < hi").replace("\n    ", "\n      "),
                "    }"]
    out += ["    return;", "  }", f"  {_setmax(c, True)}"]
    if m["init"] is not None:     # the CTA meets after it, so fz_pre's thread 0 moves no header word it reads
        out.append(f"  {names[m['init']]}();\n  fz_post();")
    others = names[m["others"]] if m["others"] is not None else None
    out += ["  for (;;) {", "    fz_pre();", "    const uint32_t sel = W<uint32_t>(H_SEL);",
            "    if (sel == FZ_END) break;",
            "    const uint32_t lo = W<uint32_t>(H_THREADS), hi = W<uint32_t>(H_THREADS + 4);",
            _dispatch_c(table, others, "sel", "lo <= threadIdx.x && threadIdx.x < hi").rstrip("\n")]
    if m.get("exit2") is not None:
        out.append(f"    if (W<uint32_t>(H_TASK) == {m['exit2']}u) break;")
    out += ["    fz_post();", "  }", "}"]
    return "\n".join(out) + "\n"


def _spec(c, names) -> dict:
    m, w3, h = c["main"], c["wg3"], c["hdr"]
    fns = {"pre": {"cubin": "runtime.cubin", "symbol": "fz_pre"},
           "post": {"cubin": "runtime.cubin", "symbol": "fz_post"},
           "wpre": {"cubin": "runtime.cubin", "symbol": "fz_wpre"}}
    for k, unit in enumerate(c["units"]):
        for i in unit["comps"]:
            fns[names[i]] = {"cubin": f"u{k}.cubin", "symbol": names[i]}
    dispatch = {"select": h["sel"], "threads": h["threads"],
                "table": {str(sel): names[i] for sel, i in sorted(m["table"].items())}}
    if m["others"] is not None:
        dispatch["others"] = names[m["others"]]
    exit2 = [{"exit_if": {"at": h["task"], "equals": m["exit2"]}}] if m.get("exit2") is not None else []
    init = [{"call": names[m["init"]]}, {"call": "post"}] if m["init"] is not None else []   # as the reference's
    steps = init + [{"loop": [
        {"call": "pre"}, {"exit_if": {"at": h["sel"], "equals": c["end"]}}, {"dispatch": dispatch}, *exit2,
        {"call": "post"}]}]
    wsteps = []
    if w3:
        wd = {"select": h["wsel"], "threads": h["wthreads"], "per_warp": h["wstride"],
              "table": {str(sel): names[i] for sel, i in sorted(w3["table"].items())}}
        if w3["others"] is not None:
            wd["others"] = names[w3["others"]]
        wsteps = [{"loop": [{"call": "wpre"},
                            {"exit_if": {"at": h["wsel"], "equals": c["end"], "per_warp": h["wstride"]}},
                            {"dispatch": wd}]}]
    used = {"pre", "post"} | ({"wpre"} if w3 else set())
    used |= {names[i] for i in range(len(names))}
    return {"schema": "sass-compose/spec@1", "arch": ARCH,
            "shell": {"cubin": "shell.cubin", "kernel": "fz_main"},
            "functions": {k: v for k, v in fns.items() if k in used},
            "programs": {"main": {"placeholder": "mkc_program_main", "cap": c["spec_cap"], "steps": steps},
                         "wg3": {"placeholder": "mkc_program_wg3", "cap": c["cap3"], "steps": wsteps}}}


# -- the arena ----------------------------------------------------------------------------------------------------

def _arena(c) -> tuple[bytes, dict]:
    """The seeded bytes both kernels start from, and the launch: the plan's offsets, grid, shared bytes, the
    regions (name -> (offset, bytes)) a difference is reported in, and the regions the reference must change
    (``runs``: a call writes each, so a region left as seeded means a component the GPU never checked)."""
    r = random.Random(f"{c['seed']}/arena")
    blocks, at = [], 0
    regions = {}

    def alloc(name, size, data=None):
        nonlocal at
        at = -(-at // 256) * 256
        off = at
        blocks.append((off, data if data is not None else r.randbytes(size)))
        regions[name] = (off, size)
        at += size
        return off

    cta_region = MAIN_THREADS * SLOT * 4
    warp_region = 32 * SLOT * 4

    def params_for(name, rec, region, chain_from):
        inp = chain_from if chain_from is not None else alloc(f"{name}.in", region)
        out = alloc(f"{name}.out", region)
        out2 = alloc(f"{name}.out2", region)
        return out, struct.pack("<8I", inp, out, out2, rec["iters"], rec["mode"], rec["salt"], rec["k0"], rec["k1"])

    inits = [params_for(f"cta{cta}.init", c["init_params"], cta_region, None)[1] for cta in range(c["ctas"])]
    if c["wg3"]:       # each warpgroup-3 warp's own, after the CTAs' (_enter): a template kernel's calls read them
        inits += [params_for(f"cta{cta}.w{w}.init", c["init_params"], warp_region, None)[1]
                  for cta in range(c["ctas"]) for w in range(4)]
    init = alloc("init.params", PARAMS * len(inits), b"".join(inits))
    recs, queue = [], [0]
    for cta, rows in enumerate(c["records"]):
        outs = []
        for k, rec in enumerate(rows):
            chain = outs[rec["chain"]] if rec["chain"] >= 0 else None
            out, block = params_for(f"cta{cta}.rec{k}", rec, cta_region, chain)
            outs.append(out)
            recs.append(struct.pack("<8I", alloc(f"cta{cta}.rec{k}.params", PARAMS, block), rec["sel"], rec["task"],
                                    rec["lo"], rec["hi"], 0, 0, 0))
        queue.append(len(recs))
    wrecs, wqueue = [], [0]
    for cta in range(c["ctas"]):
        for w in range(4):
            rows = c["wrecords"][cta][w] if c["wrecords"] else []
            outs = []
            for k, rec in enumerate(rows):
                chain = outs[rec["chain"]] if rec["chain"] >= 0 else None
                out, block = params_for(f"cta{cta}.w{w}.rec{k}", rec, warp_region, chain)
                outs.append(out)
                wrecs.append(struct.pack("<8I", alloc(f"cta{cta}.w{w}.rec{k}.params", PARAMS, block), rec["sel"],
                                         rec["task"], 0, 0, 0, 0, 0))
            wqueue.append(len(wrecs))
    tables = {"recs": b"".join(recs) or bytes(REC), "queue": struct.pack(f"<{len(queue)}I", *queue),
              "wrecs": b"".join(wrecs) or bytes(REC), "wqueue": struct.pack(f"<{len(wqueue)}I", *wqueue)}
    offs = {k: alloc(k, len(v), v) for k, v in tables.items()}
    size = -(-at // 256) * 256
    arena = bytearray(size)
    for off, data in blocks:
        arena[off:off + len(data)] = data
    launch = {"grid": c["ctas"], "block": 512, "smem": SMEM_BYTES, "arena": size, "init": init,
              "nthreads": MAIN_THREADS, **offs, "regions": regions,
              "runs": sorted({region for region, _ in runs(c)}),
              "shell": {"cubin": "composed.cubin", "kernel": "fz_main"},
              "ref": {"cubin": "ref.cubin", "kernel": "fz_ref"},
              # each template unit's kernel, as the composer reads it and built with the reference's flags (its twin)
              "templates": [{"unit": f"u{k}.cu", "cubin": f"u{k}.cubin", "twin": f"u{k}.twin.cubin", "kernel": "fz_t"}
                            for k in range(len(c["units"]))]}
    return bytes(arena), launch
