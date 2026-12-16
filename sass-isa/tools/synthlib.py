"""Runtime routing, target selection and word verification."""

import hashlib as _hashlib

import json

import os

import re

import threading as _threading

from pathlib import Path

import sys

from rsi_core import identity as _rsi_identity, nvdisasm as _nvd, paths as _paths  # noqa: E402

from rsi_core import forksafe  # noqa: E402

ARCH = os.environ.get("SYNTH_ARCH") or None   # "" is not a named arch either

if ARCH is None:
    # The ambient SM103a default once scored one arch's data under another's
    # identity. Interactive use keeps it, loudly; a per-arch gate sets
    # SYNTH_REQUIRE_ARCH=1 and gets a hard error instead.
    if os.environ.get("SYNTH_REQUIRE_ARCH") == "1":
        raise SystemExit(
            "[synthlib] SYNTH_ARCH is unset but SYNTH_REQUIRE_ARCH=1: a gate "
            "path must name its architecture explicitly (e.g. "
            "SYNTH_ARCH=SM100a).  Refusing to default to SM103a -- that would "
            "score this arch's artifacts under another arch's identity.")
    ARCH = "SM103a"
    print("[synthlib] SYNTH_ARCH unset -- defaulting SM103a (W8)", file=sys.stderr)

TMPDIR = Path(os.environ.get("SYNTH_TMP") or
              Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
              / "sass_isa_synth")

MASK128 = (1 << 128) - 1

from rsi_core.sass_text import norm_sass  # noqa: E402,F401

PC_RELATIVE = {
    "BRA", "BRX", "BRXU", "CALL", "CALLU", "JMP", "JMX", "JMXU", "RET",
    "BSSY", "BSYNC", "BREAK", "PBK", "SSY", "CAL", "PRET",
    # these render their target pc-dependently too (verified on nvdisasm 13.3)
    "WARPSYNC", "LEPC", "ULEPC",
}

def nvdisasm_batch(ics, arch=None):
    """{ic: gold} for legal ICs (oracle_batch)."""
    return oracle_batch(ics, arch=arch)

ORACLE_CACHE = TMPDIR / f"oracle_cache_{ARCH}.txt"

ARCH_LOCK = forksafe.held(_threading.RLock())

def arch_default_cache(cdir):
    """The per-arch oracle cache file of `cdir`."""
    return TMPDIR / f"oracle_cache_{cdir}.txt"

def canon_arch(value):
    """One spelling per arch ("sm_120a", "120a" -> "SM120a"); others unchanged."""
    m = re.fullmatch(r"(?:sm_?)?([0-9]+a?)", str(value or "").strip(), re.IGNORECASE)
    return "SM" + m.group(1).lower() if m else value

def set_arch(cdir):
    """Make `cdir` (e.g. "SM120a") this process's arch: ARCH, the per-arch oracle
    cache and the SYNTH_ARCH children inherit.
    Oracle defaults read these at call time."""
    global ARCH, ORACLE_CACHE
    with ARCH_LOCK:
        ARCH = cdir
        ORACLE_CACHE = arch_default_cache(cdir)
        os.environ["SYNTH_ARCH"] = cdir

def arch_snapshot():
    """(ARCH, ORACLE_CACHE) read atomically w.r.t. set_arch."""
    with ARCH_LOCK:
        return ARCH, ORACLE_CACHE

def arch_is(cdir):
    """Whether all of set_arch's state names `cdir` (not only ARCH)."""
    with ARCH_LOCK:
        return (ARCH == cdir and os.environ.get("SYNTH_ARCH") == cdir
                and ORACLE_CACHE == arch_default_cache(cdir))

def _norm_gold(s):
    """norm_sass costs ~2-3 us per line; skip it for already-normal text."""
    if ("  " in s or "\t" in s or " ," in s or '(*"' in s or "/*" in s
            or s != s.strip() or s.endswith(";")):
        return norm_sass(s)
    return s

def oracle_texts(ics, arch=None):
    """[gold | None] aligned to ics: rsi_core.nvdisasm.words() (offset-0 text) with norm_sass
    applied, None = illegal. `arch` None is the current ARCH, never the one at import. A failed
    nvdisasm raises (rsi_core.nvdisasm.Error / Unavailable); it never reads as illegal."""
    ics = [ic & MASK128 for ic in ics]
    return [_norm_gold(t) if t else None for t in _nvd.words(ics, arch or ARCH)] if ics else []

def oracle_batch(ics, arch=None, cache_file=None, retain_new=True):
    """{ic: gold} for the legal ICs (oracle_texts); cache_file and retain_new are accepted for old
    callers: the door keeps one store."""
    ics = [ic & MASK128 for ic in ics]
    return {ic: t for ic, t in zip(ics, oracle_texts(ics, arch)) if t}

ROUTER_IMPL = "rv7"

def routing_disqualify_key(v):
    """routing_disqualify clauses as (start, len, kind, value); kind 0 equals,
    1 not_equals, 2 non-zero. Empty when absent."""
    out = []
    for c in (v.get("routing_disqualify") or []):
        if isinstance(c, dict):
            fld = c.get("field")
            if not fld:
                continue
            st, ln = fld[0], fld[1]
            if "equals" in c:
                out.append((st, ln, 0, c["equals"]))
            elif "not_equals" in c:
                out.append((st, ln, 1, c["not_equals"]))
            else:
                out.append((st, ln, 2, 0))
        elif isinstance(c, (list, tuple)) and len(c) == 2:
            out.append((c[0], c[1], 2, 0))
    return tuple(out)

def route_when_key(v):
    """route_when clauses as ((windows...), (sorted values...)); empty when
    absent. Mirrors variant_resolve.route_when_qualified / resolver.rs."""
    out = []
    for c in (v.get("route_when") or []):
        if not isinstance(c, dict):
            continue
        fld = c.get("field")
        if not fld:
            continue
        if isinstance(fld[0], (list, tuple)):
            wins = tuple((w[0], w[1]) for w in fld if len(w) == 2)
        elif len(fld) == 2:
            wins = ((fld[0], fld[1]),)
        else:
            continue
        vset = c.get("value_in")
        if vset is None:
            continue
        out.append((wins, tuple(sorted(vset))))
    return tuple(out)

def routing_signature(schema):
    """MD5 over every variant's routing inputs (find_variant's: opcode,
    opcode_parts, reserved_bits, disqualify/route_when, dict order), the whole
    control_legality table that vetoes the winner, and the router version, so the
    shared index invalidates when routing changes. The table goes in whole and in
    document order (a split's repeated joint key takes its last spelling), not
    field by field. It does not hash the variant fields the veto also reads (each
    operand's reuse_bit, emit_when, emit_force_when and the like) or the veto's
    code, so an edit that moves only those keeps the old index until ROUTER_IMPL
    moves."""
    h = _hashlib.md5(ROUTER_IMPL.encode())
    h.update(json.dumps(schema.get("control_legality")).encode())
    variants = schema.get("variants", {})
    for idx, (vk, v) in enumerate(variants.items()):
        op = v.get("opcode") or {}
        h.update(repr((
            idx, vk, op.get("start"), op.get("len"), op.get("value"),
            [(p.get("start"), p.get("len"), p.get("value"))
             for p in (v.get("opcode_parts") or [])],
            [(rb.get("start"), rb.get("len"), rb.get("value", 0))
             for rb in (v.get("reserved_bits") or [])],
            routing_disqualify_key(v),
            route_when_key(v),
        )).encode())
    return h.hexdigest()

def _compile_route_entry(idx, vk, v):
    """One variant's compiled routing candidate:
    ((opcode start, len), opcode value,
     (idx, vk, specificity,
      opcode_part[(shifted_mask, shifted_value)],
      reserved[(shifted_mask, shifted_value)],
      disqualify[(shifted_mask, shifted_value, kind)],
      route_when[(((start, field_mask, output_shift), ...), value_set)]))"""
    op = v.get("opcode") or {}
    sl = (op.get("start", 0), op.get("len", 0))
    raw_parts = tuple(
        (p.get("start", 0), p.get("len", 0), p["value"])
        for p in (v.get("opcode_parts") or [])
        if "value" in p
    )
    parts = tuple(
        (((1 << ln) - 1) << st, value << st)
        for st, ln, value in raw_parts
    )
    rbs = tuple(
        (((1 << ln) - 1) << st, value << st)
        for st, ln, value in (
            (rb.get("start", 0), rb.get("len", 0), rb.get("value", 0))
            for rb in (v.get("reserved_bits") or [])
        )
    )
    rdq = tuple(
        (((1 << ln) - 1) << st, value << st, kind)
        for st, ln, kind, value in routing_disqualify_key(v)
    )
    rwq = []
    for wins, values in route_when_key(v):
        shift = 0
        compiled_wins = []
        for st, ln in wins:
            compiled_wins.append((st, (1 << ln) - 1, shift))
            shift += ln
        rwq.append((tuple(compiled_wins), frozenset(values)))
    return sl, op.get("value"), (
        idx, vk, sum(ln for _st, ln, _value in raw_parts),
        parts, rbs, rdq, tuple(rwq))

def _compile_route_buckets(variants):
    buckets = {}
    for idx, (vk, v) in enumerate(variants.items()):
        sl, val, entry = _compile_route_entry(idx, vk, v)
        buckets.setdefault(sl, {}).setdefault(val, []).append(entry)
    return buckets

_ROUTER_BASE_CACHE = []   # [[variants, keys, vals, value_ids, buckets], ..] newest-first

_ROUTER_BASE_LOCK = _threading.Lock()

_ROUTER_BASE_CACHE_MAX = 34   # live base + alternates (one per worker thread)

def _router_base_buckets(variants):
    keys = tuple(variants)
    vals = tuple(variants.values())
    ids = tuple(map(id, vals))
    with _ROUTER_BASE_LOCK:
        for ent in _ROUTER_BASE_CACHE:
            if ent[0] is variants and ent[1] == keys and ent[3] == ids:
                return ent[4]
    buckets = _compile_route_buckets(variants)
    with _ROUTER_BASE_LOCK:
        _ROUTER_BASE_CACHE.insert(0, [variants, keys, vals, ids, buckets])
        del _ROUTER_BASE_CACHE[_ROUTER_BASE_CACHE_MAX:]
    return buckets

def _overlay_route_buckets(variants, overlay):
    """Splice `overlay` ({vk: candidate}) onto the memoized base buckets with
    `{**variants, **overlay}` semantics; base lists are never mutated."""
    base = _router_base_buckets(variants)
    buckets = {sl: dict(table) for sl, table in base.items()}
    n = len(variants)
    appended = 0
    for vk, cand in overlay.items():
        old = variants.get(vk)
        if old is not None:
            oop = old.get("opcode") or {}
            osl = (oop.get("start", 0), oop.get("len", 0))
            lst = list(buckets[osl][oop.get("value")])
            pos = next(i for i, e in enumerate(lst) if e[1] == vk)
            idx = lst[pos][0]
            del lst[pos]
            buckets[osl][oop.get("value")] = lst
        else:
            idx = n + appended
            appended += 1
        nsl, nval, entry = _compile_route_entry(idx, vk, cand)
        table = buckets.setdefault(nsl, {})
        table[nval] = table.get(nval, []) + [entry]
    return buckets

def build_router(schema, overlay=None):
    """Fast ic -> variant_key router with schema_decode.find_variant semantics:
    among variants whose opcode and valued opcode_parts match, rank by
    (-reserved_bits violations, matched opcode_part bits), first in dict order on
    ties. Buckets on the canonical primary-opcode window. Parity gates:
    tests/test_router_parity.py and test_router_overlay.py (bump
    ROUTER_IMPL on semantic change).

    `overlay` ((vk, candidate) or a dict) routes like the merged variants while
    reusing a memoized base compile; the winner is a strict total order over
    (-violations, specificity, -idx), so splice position does not matter.

    A schema's control_legality table vetoes the winner, as the engine does: the
    word then routes to None (variant_resolve.control_veto, the one copy).
    `route(ic, body_only=True)` skips that veto, for a caller that reads only the
    instruction and judges the control word itself. It skips the table only: a
    variant whose own route_when reads control bits (bits 105-127; sm_100a's
    LEA_1C11 reads stall and yield, and each arch has a few) still judges them."""
    import variant_resolve
    # precompile masks and widths: the route closure runs millions of ICs
    variants = schema.get("variants", {})
    if overlay is None:
        buckets = _compile_route_buckets(variants)
        merged = variants
    else:
        ov = dict([overlay]) if isinstance(overlay, tuple) else dict(overlay)
        buckets = _overlay_route_buckets(variants, ov)
        merged = {**variants, **ov}
    veto = variant_resolve.control_veto(schema)
    layouts = [(st, (1 << ln) - 1, table) for (st, ln), table in buckets.items()]

    def route(ic, body_only=False):
        best_vk = None
        best_spec = -1
        best_viol = 0
        best_idx = 0
        for st, mask, table in layouts:
            candidates = table.get((ic >> st) & mask)
            if not candidates:
                continue
            for idx, vk, spec, parts, rbs, rdq, rwq in candidates:
                ok = True
                for part_mask, expected in parts:
                    if (ic & part_mask) != expected:
                        ok = False
                        break
                if not ok:
                    continue
                # a value the variant cannot represent drops it, like an opcode mismatch
                for field_mask, expected, kind in rdq:
                    raw = ic & field_mask
                    if ((kind == 0 and raw == expected)
                            or (kind == 1 and raw != expected)
                            or (kind == 2 and raw != 0)):
                        ok = False
                        break
                if not ok:
                    continue
                # outside its route_when value set the variant drops out
                for wins, values in rwq:
                    value = 0
                    for start, field_mask, output_shift in wins:
                        value |= ((ic >> start) & field_mask) << output_shift
                    if value not in values:
                        ok = False
                        break
                if not ok:
                    continue
                viol = 0
                for field_mask, expected in rbs:
                    if (ic & field_mask) != expected:
                        viol += 1
                if (best_vk is None
                        or viol < best_viol
                        or (viol == best_viol
                            and (spec > best_spec
                                 or (spec == best_spec
                                     and idx < best_idx)))):
                    best_vk = vk
                    best_spec = spec
                    best_viol = viol
                    best_idx = idx
        if (best_vk is not None and veto is not None and not body_only
                and veto(best_vk, merged[best_vk], ic) is not None):
            return None
        return best_vk
    return route
