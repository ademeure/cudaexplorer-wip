"""The native stall walks (Rust: sass-isa/native/stallwalk).

verify_kernel's and repair_schedule's walks run in Rust as SASS_NATIVE_WALK
says (unset, 1 or auto: native, the product default, with Python answering a
refusal; 0: Python, the reference; shadow: both, differences reported;
shadow-strict: differences raise). This module packs what the walk reads into one int64 array (_SECTIONS)
and answers its floor callback from the live Python floor functions, memoized
by interned argument values; anything but None or a small int refuses. The
library is SASS_NATIVE_WALK_LIB or the monorepo sibling build.
docs/perf/NATIVE_STALLWALK.md has the design.
"""
import ctypes
import marshal
import os
import sys
import types
from pathlib import Path

import native_lib

ABI = 10         # 10: multi-file src_hash replacing stallwalk_src
MAGIC = 0x5357_414C_4B56_0001
_SECTIONS = (
    "SCALARS", "STALL", "WRTDB", "READB", "WATDB", "FLAGS", "GUARD", "GPRED",
    "EGRD", "CQ", "CQS", "CRQ", "CRQS", "CRQR", "CRQG", "CWR", "XRD", "IFK",
    "SBPID", "READS_OFF", "READS", "R_RAWCID", "R_SBCID", "WRITES_OFF",
    "WRITES", "W_RAWPID", "W_WAWPID", "W_HBPID", "W_WAWCID", "W_WARCID",
    "W_EWARCID", "WREADS_OFF", "WREADS", "WR_WARPID", "WR_EWARPID", "PW_OFF",
    "PW", "REG_KIND", "IF_FLOOR", "IF_MAX", "IF_BRK", "ORD_ROW",
    "ORD_FORMS_OFF", "ORD_FORMS", "FWD_OFF", "FWD", "FWD_FLT", "BACK_OFF",
    "BACK", "BACK_FLT", "FLT_TAG", "FLT_OFF", "FLT", "JUMPS", "JOPQ",
    "OF_IDX", "OF_CID", "OF_CID2", "OF_CQ", "OF_ROWS_OFF", "OF_ROWS",
    "W_HBR_PID", "W_HBW_PID", "HB_OFF", "HB", "W_SBPID", "W_SBWPID",
    "FSIG_ID", "RAW_MARKERS", "ACTIVE_ROWS")

# row flags (the crate's RF_*)
RF_NOSB, RF_SKIP, RF_NEVER, RF_XL, RF_BRK = 1, 2, 4, 8, 16
RF_RAWNB, RF_EBIND, RF_CWO, RF_END, RF_SRC = 32, 64, 128, 256, 512
RF_OPQ, RF_LAND, RF_GUNI, RF_SATR = 1024, 2048, 4096, 8192
RF_WAWNB = 16384    # a WAW-law producer (barriers.waw_law_producer)

# floor kinds (the callback's ``kind``; 5 is retired). K_SBW: a scoreboarded
# WAW-law window (ABI 5); K_SATW: _sat_waw_refuses for two rows off
# SAT_INTERLOCKED, 0 / 1 (ABI 6)
K_RAW, K_WAW, K_WARW, K_EWAR, K_LAW, _K_RETIRED, K_WARO, K_HBF_RAW, \
    K_HBF_WAW, K_SBW, K_SATW = range(11)
NONE = -(1 << 63)
ERR = NONE + 1
REC_KINDS = ("raw", "waw", "war", "bar", "path")
_KIND_ID = {"R": 0, "UR": 1, "P": 2, "UP": 3}

CRATE = Path(__file__).resolve().parents[2] / "native" / "stallwalk"

#: The verify_schedule Python the Rust re-implements: its sources are the port
#: stamp, and each must still be the stamped object at every call.
PORTED = (
    "verify_kernel", "join_state", "join_windows", "snapshot_windows",
    "edge_snapshot", "edge_windows", "queue_read", "write_windows",
    "GuardMasks", "readers_inside", "prune_prior", "horizon_limit",
    "wait_keys", "_canon_back", "_canon_snap", "path_passes", "xu_ordered",
    "reenter_row", "_reach", "jump_rows", "Reach", "reach_for",
    "_sat_spacing", "_sat_refuses", "_sat_waw_refuses", "_opq_keep",
    "_opaque_rows", "_back_equal", "_back_groups", "_snap_groups", "floor_bound",
    "drop_readers", "extend_covers", "set_barriers", "reach_rules", "cover_rules")
#: What the packer and callback read of verify_schedule per call, live
#: (test_stallwalk_native checks the list is exact).
PACKED = ("SAT_INTERLOCKED", "XU_ORDER_TRIES",
          "_ALWAYS", "_canon_arch", "_kind",
          "path_passes", "war_reads", "_sat_waw_refuses", "_MemoChain")

_vs = None


def _verify_schedule():
    global _vs
    if _vs is None:
        import verify_schedule
        _vs = verify_schedule
    return _vs


#: The predict_stall Python the Rust re-implements (repair_schedule and its
#: walk's helpers); the crate's REF_SHA covers both lists.
PORTED_REPAIR = ("repair_schedule", "_opq_open", "_opq_form_key", "_opq_order",
                 "_opq_row", "_floor_memo_key", "_ckpts_upto", "_walk_kept",
                 "_scan_resume_row", "_opaque_resume", "_opaque_scan_key",
                 "_memo_arg", "_call_state")


def _predict_stall():
    import predict_stall
    return predict_stall




PORTED_PARTS = ("_dirty_regs", "_lst_after", "_merge_snap", "_restrict_snap")


def _repair_parts():
    import repair_parts
    return repair_parts


# The native walk interns the callback's form arguments. A change to how those forms are
# consumed must invalidate the old reference stamp, even while Python supplies the number.
QUERY_FORMS = ("prepare_fixed_raw", "prepare_fixed_write")


def _floor_queries():
    import floor_queries
    return floor_queries


LIB = native_lib.Library("stallwalk", CRATE, ABI,
                         lambda: os.environ.get("SASS_NATIVE_WALK_LIB"),
                         [(_verify_schedule, PORTED),
                          (_predict_stall, PORTED_REPAIR),
                          (_repair_parts, PORTED_PARTS),
                          (_floor_queries, QUERY_FORMS)],
                         tell=("verify_kernel's and repair_schedule's walks", "SASS_NATIVE_WALK"))
#: refusals by design: a patched helper, an input past the native arithmetic's
#: bound, a state Python would fail on, a gate the Python speed paths keep too
STATS = native_lib.Stats("stallwalk", expected=("patched:", "bound:",
                                                "shape:", "gate:", "callback:"))


class _Same:
    """An object compared by identity in a _state value (held, so its id
    cannot be reused)."""
    __slots__ = ("o",)

    def __init__(self, o):
        self.o = o

    def __eq__(self, other):
        return isinstance(other, _Same) and other.o is self.o

    __hash__ = None


def _table_snapshot(v):
    """``v`` as bytes that are equal only for equal tables, far cheaper than the deep copy it
    replaces, which is still what a table marshal cannot write gets. Format version 2 writes no
    object references: from version 3 on the bytes also depend on how many references each inner
    object has at that moment, so one table could give two snapshots and refuse a good native
    call. The bytes follow a dict's order, so a reordered table reads as changed, which only costs
    that call its native result."""
    try:
        return marshal.dumps(v, 2)
    except ValueError:
        import copy
        return copy.deepcopy(v)


def _state(c):
    """What the packed data and gates read, as a value: a floor callback that
    changes any of it mid-call makes the call refuse and Python run it."""
    vs = _verify_schedule()
    ps = _predict_stall()
    chain = c.get("chain")
    # every packed set, dict and table by value (a callback may change one in place)
    ift = {k: (t.default, dict(t.floors), frozenset(t.exempt),
               frozenset(t.exempt_pipes), t.max, t.brk)
           for k, t in (c.get("_ift") or {}).items()}
    import silicon_rules
    arch = c.get("arch")
    try:
        table = _table_snapshot(silicon_rules._issue_table(arch))
    except Exception:   # noqa: BLE001 -- no table: compared as such
        table = None
    # the packer's live helpers by identity, and the chain's overlays and switches
    fns = tuple(_Same(getattr(vs, n, None)) for n in PACKED)
    return (vs.EDGE_SINK is None, _table_snapshot(vs.SAT_INTERLOCKED),
            vs.XU_ORDER_TRIES, vs._ALWAYS, vs.PATH_PASSES, vs.PATH_PASSES_MAX,
            frozenset(vs.ISSUE_FLOOR_BREAKS), frozenset(vs.CROSS_LANE_READERS),
            ift, table, _table_snapshot(ps.ARCH_ALIAS), fns,
            ps._call_state().REASONS, ps.REPAIR_MEMO, ps._REPAIR_FORMS,
            _Same(ps._CALL_POLICY),
            _Same(getattr(chain, "unsafe", None)), getattr(getattr(chain, "unsafe", None), "_gen", None),
            _Same(getattr(chain, "reference", None)),
            _Same(getattr(chain, "calib", None)),
            chain.war_role_state(arch) if getattr(chain, "war_role_falls", None) else (),
            getattr(chain, "position_aware", None),
            getattr(chain, "waw_regs", None))


def mode():
    return native_lib.mode(os.environ.get("SASS_NATIVE_WALK"))


class Refused(Exception):
    """The native walk cannot answer this call (the Python walk runs)."""


class _Tab:
    """An interning table: value -> id in first-seen order."""

    def __init__(self):
        self.ids = {}
        self.names = []

    def id(self, x):
        k = self.ids.get(x)
        if k is None:
            k = self.ids[x] = len(self.names)
            self.names.append(x)
        return k


def _tok(tab, x):
    return -1 if x is None else tab.id(x)


def _int(x):
    if type(x) is not int or not -(1 << 40) < x < (1 << 40):
        raise Refused("bound: not a small int: %r" % (x,))
    return x


_PLAIN = frozenset((str, int, bool, type(None), float))

_UNITS = None
_ROW = None


def _units_type():
    global _UNITS
    if _UNITS is None:
        from analyze_deps import Units
        _UNITS = Units
    return _UNITS


def _row_type():
    global _ROW
    if _ROW is None:
        from unsafe_rows import Row
        _ROW = Row
    return _ROW


def _key(v, cache=None):
    """The native memo key of a floor argument, by exact value: plain values
    themselves, tuples by parts, an analyze_deps.Units by type, str value and
    attributes (kept in ``cache`` by identity), an unsafe_rows.Row by its
    key. Any other type refuses: its
    state or __eq__ is nothing a key can trust (a str subclass aliased two
    positions)."""
    if type(v) is tuple:
        for x in v:
            if type(x) not in _PLAIN:
                break
        else:
            return v
        return tuple([x if type(x) in _PLAIN else _key(x, cache) for x in v])
    if type(v) in _PLAIN:
        return v
    if type(v) is _row_type():
        return v.key()
    if type(v) is not _units_type():
        raise Refused("gate: a floor argument the native key cannot hold by "
                      "value (%s)" % type(v).__name__)
    if cache is not None:
        got = cache.get(id(v))
        if got is not None and got[0] is v:
            return got[1]
    d = getattr(v, "__dict__", None)
    k = (type(v), str.__str__(v),
         tuple(sorted((n, _key(x, cache)) for n, x in d.items())) if d else ())
    if cache is not None:
        cache[id(v)] = (v, k)
    return k


def _csr(rows):
    off, data = [0], []
    for r in rows:
        data.extend(r)
        off.append(len(data))
    return off, data


def pack_verify(c):
    """(int64 sections, decode tables) for stallwalk_verify from ``c``."""
    return pack(c, "verify")


def _walk_options(c):
    from stall_rows import UNPRUNED_WINDOWS, FOCUS_ROW, FOCUS_CHECK_SPACING
    return (c.get("unpruned", UNPRUNED_WINDOWS.get()),
            c.get("focus", FOCUS_ROW.get()),
            c.get("check_spacing", FOCUS_CHECK_SPACING.get()))


def _markers(c, regs):
    a2i = {a: i for i, a in enumerate(c["addrs"])}
    r2i = {r: i for i, r in enumerate(regs)}
    return [v for p, a, r in c.get("needed_rawfl", ()) for v in
            (_int(p), a2i[a], r2i[r])]


def _active_rows(c):
    rows = c.get("active_rows")
    return [1] * len(c["metas"]) if rows is None else [
        int(i in rows) for i in range(len(c["metas"]))]


def pack(c, mode):
    """(int64 sections, decode tables) from the walk's context ``c`` (``mode``
    "verify" or "repair"); a window is rebuilt from its producer row ``erep``."""
    vs = _verify_schedule()
    metas, ctrls, stalls = c["metas"], c["ctrls"], c["stalls"]
    full_sig, gm, pe = c["full_sig"], c["gm"], c["pe"]
    n = len(metas)
    unpruned, focus, check_spacing = _walk_options(c) if mode == "verify" else (False, None, False)
    _kd, _kind = {}, vs._kind

    def kind_of(r):
        # verify_schedule._kind, once per register name
        k = _kd.get(r)
        if k is None:
            k = _kind(r)
            if type(r) is str:
                _kd[r] = k
        return k
    regs = _Tab()
    toks = _Tab()
    ids = _Tab()      # the floor memo's argument-tuple ids
    guards = _Tab()

    def reg(x):
        return regs.id(x)
    rawpa, rawca, deppa, depca = c["_raw_pa"], c["_raw_ca"], c["_dep_pa"], c["_dep_ca"]
    war_kd = c["_war_kd"]     # a WAR's kind: 'P.G' / 'UP.G' against the reader's guard
    sbpa, sbca, ewarpa, pkey = c["_sb_pa"], c["_sb_ca"], c["_ewar_pa"], c["_pkey"]
    ewarca = c["_ewar_ca"]

    erep = c["erep"]
    verify = mode == "verify"

    kcache = {}

    def iid(tag, v):
        return ids.id((tag, _key(v, kcache)))
    flags = [0] * n
    rows = {k: [0] * n for k in ("guard", "gpred", "egrd", "cq", "cqs", "crq",
                                 "crqs", "crqr", "crqg", "cwr", "xrd", "ifk",
                                 "sbpid")}
    reads_l, rawcid_l, sbcid_l = [], [], []
    writes_l, rawpid_l, wawpid_l, hbpid_l, wawcid_l, warcid_l, ewarcid_l = (
        [], [], [], [], [], [], [])
    wreads_l, warpid_l, ewarpid_l, pw_l = [], [], [], []
    hbr_l, hbw_l = [], []
    sbpid_l, sbwpid_l = [], []
    rcid, wcid = {}, {}    # (row, register) -> its consumer ids
    cq, cqs, crq, crqs = c["cq"], c["cqs"], c["crq"], c["crqs"]
    crqr, crqg, cwr, cwo = c["crqr"], c["crqg"], c["cwr"], c["cwo"]
    xrd, xor_ = c["xrd"], c["xor_"]
    nosb, rawnb, e_bind, e_grd = c["nosb"], c["rawnb"], c["e_bind"], c["e_grd"]
    wawnb = c["wawnb"]
    sbwpa = c.get("_sbw_pa")
    skips = c["skips"]
    land = gm.land
    ifp = c["_ifp"]
    ift = c["_ift"]
    ifkeys = sorted(ifp)
    ifkid = {k: x for x, k in enumerate(ifkeys)}
    # RF_SATR: a saturated window from the row refuses (its root is not interlocked)
    held = (vs.SAT_INTERLOCKED.get(vs._canon_arch(c["arch"]), frozenset())
            if verify else None)
    for i in range(n):
        reads, writes, sk, root, _bar = metas[i]
        w = ctrls[i]
        if not (w[2] == 7 or 0 <= w[2] <= 5) or not (w[3] == 7 or 0 <= w[3] <= 5) \
                or not 0 <= w[4] <= 63:
            raise Refused("bound: a control word field out of range")
        f = 0
        if nosb[i]:
            f |= RF_NOSB
        if skips[i]:
            f |= RF_SKIP
        if gm.never[i]:
            f |= RF_NEVER
        if gm.xl[i]:
            f |= RF_XL
        if gm.brk[i]:
            f |= RF_BRK
        if rawnb[i]:
            f |= RF_RAWNB
        if wawnb[i]:
            f |= RF_WAWNB
        if e_bind[i]:
            f |= RF_EBIND
        if cwo[i]:
            f |= RF_CWO
        if i in pe.ends:
            f |= RF_END
        if i in pe.src:
            f |= RF_SRC
        if i in pe.opq:
            f |= RF_OPQ
        if i in land:
            f |= RF_LAND
        if held is not None and full_sig[i].split(".", 1)[0] not in held:
            f |= RF_SATR
        g = gm.g[i]
        if g is not None:
            rows["guard"][i] = guards.id(g[0])
            rows["gpred"][i] = reg(g[1])
            if kind_of(g[1]) == "UP":
                f |= RF_GUNI
        else:
            rows["guard"][i] = rows["gpred"][i] = -1
        flags[i] = f
        rows["egrd"][i] = -1 if e_grd[i] is None else reg(e_grd[i])
        for k, tab in (("cq", cq), ("cqs", cqs), ("crq", crq), ("crqs", crqs),
                       ("crqr", crqr), ("crqg", crqg), ("cwr", cwr)):
            rows[k][i] = _tok(toks, tab[i])
        rows["xrd"][i] = -1 if xrd is None or xrd[i] is None else toks.id(xrd[i])
        if verify:
            pk = full_sig[i] if full_sig[i] in ifp else (root if root in ifp else None)
        else:
            pk = c["_prod_key"][i]
        rows["ifk"][i] = -1 if pk is None else ifkid[pk]
        # (retired in ABI 5: the RAW law's producer side is per register; W_SBPID)
        rows["sbpid"][i] = -1
        reads_l.append([reg(r) for r in reads])
        rc = [iid("rawc", rawca(r, i)) for r in reads]
        sc = [iid("sbc", sbca(r, i)) if verify else -1 for r in reads]
        rawcid_l.append(rc)
        sbcid_l.append(sc)
        for r, a, b in zip(reads, rc, sc):
            rcid.setdefault((i, r), (a, b))
        writes_l.append([reg(r) for r in writes])
        e = erep(i)
        rp = [iid("raw", (rawpa(e, r), kind_of(r))) for r in writes]
        wp = [iid("waw", (deppa("waw", e, r), kind_of(r))) for r in writes]
        rawpid_l.append(rp)
        wawpid_l.append(wp)
        # a scoreboarded window's laws: RAW (per register) and
        # WAW
        sbp = [iid("sb", sbpa(i, r)) if verify else -1 for r in writes]
        sbw = [iid("sbw", (sbwpa(i), kind_of(r))) if verify else -1
               for r in writes]
        sbpid_l.append(sbp)
        sbwpid_l.append(sbw)
        hbpid_l.append([ids.id(("hb", pkey(i, r), r)) for r in writes])
        # floor_bound's floor_of(cls, i, r, c, clean), keyed by the ids of what
        # the floors read (equal id tuples iff equal values)
        if verify:
            ef = (0, metas[i][2], full_sig[i], 7, 0, i, None)
            law = sbp if rawnb[i] else [-1] * len(writes)
            wlaw = sbw if wawnb[i] else [-1] * len(writes)
        else:
            ef = (0, metas[i][2], 7, 0, i, None)
            el = (0, metas[i][2], 0, 0, i, None)
            law = ([iid("raw", (rawpa(el, r), kind_of(r))) for r in writes]
                   if rawnb[i] else [-1] * len(writes))
            wlaw = ([iid("waw", (deppa("waw", el, r), kind_of(r)))
                     for r in writes] if wawnb[i] else [-1] * len(writes))
        if e == ef:
            efr, efw = rp, wp
        else:
            efr = [iid("raw", (rawpa(ef, r), kind_of(r))) for r in writes]
            efw = [iid("waw", (deppa("waw", ef, r), kind_of(r)))
                   for r in writes]
        hbr_l.append([ids.id(("hbr", a, bool(rawnb[i]), b))
                      for a, b in zip(efr, law)])
        hbw_l.append([ids.id(("hbw", a, bool(wawnb[i]), b))
                      for a, b in zip(efw, wlaw)])
        wc = [iid("wawc", depca("waw", r, i)) for r in writes]
        wawcid_l.append(wc)
        for r, a in zip(writes, wc):
            wcid.setdefault((i, r), a)
        warcid_l.append([iid("warc", depca("war", r, i)) for r in writes])
        ewarcid_l.append([iid("ewarc", ewarca(i)) for _r in writes])
        wr = vs.war_reads(reads)
        wreads_l.append([reg(r) for r in wr])
        warpid_l.append([iid("war", (deppa("war", e, r), war_kd(i, r))) for r in wr])
        ewarpid_l.append([iid("ewar", (ewarpa(e, r), kind_of(r))) for r in wr])
        pw_l.append([reg(p) for p in gm.pw[i]])
    # the issue floors: per key, per row
    if_floor = []
    for k in ifkeys:
        t = ift[k]
        by_root = {}    # a table's floor depends on the root alone: asked once per root
        for i in range(n):
            root = metas[i][3]
            f = by_root.get(root)
            if f is None:
                f = by_root[root] = _int(t.floor_for(root))
            if_floor.append(f)
    if_max = [_int(ift[k].max) for k in ifkeys]
    # a flow break pays: verify_kernel the table's ``brk``, repair_schedule its ``max``
    if_brk = [_int(ift[k].brk if verify else ift[k].max) for k in ifkeys]
    # the XU orderers
    ord_row = [x for x, _f in xor_]
    ord_forms = [[toks.id(f) for f in sorted(fs, key=repr)] for _x, fs in xor_]
    # edges and their filters (by the filter object's identity)
    flt_ids, flt_tag, flt_sets = {}, [], []

    def fid(s, d):
        f = pe.flt.get((s, d))
        if f is None:
            return -1
        k = id(f)
        if k not in flt_ids:
            flt_ids[k] = len(flt_tag)
            tag, keep = f
            flt_tag.append({"regs": 0, "rows": 1, "outer": 2}[tag])
            flt_sets.append([reg(x) for x in keep] if tag == "regs"
                            else [int(x) for x in keep])
        return flt_ids[k]
    fwd_rows, fwd_flt, back_rows, back_flt = [], [], [], []
    for i in range(n):
        ds = list(pe.fwd.get(i, ()))
        fwd_rows.append(ds)
        fwd_flt.append([fid(i, d) for d in ds])
        bs = list(pe.back.get(i, ()))
        back_rows.append(bs)
        back_flt.append([fid(i, d) for d in bs])
    jumps = []
    for s, d in pe.je[0]:
        jumps += [_int(s), _int(d)]
    # the opaque scan's consumer forms (verify_kernel._vforms), per kind block and register.
    # The crate reads them only at an RF_OPQ row (opaque_cands), so a kernel with no such row
    # skips building them and sends empty forms, which pass the crate's layout check. A crate
    # change that reads them anywhere else must build them for every kernel again
    # (docs/perf/NATIVE_STALLWALK.md).
    nregs0 = len(regs.names)
    of_cid, of_cid2, of_cq, of_rows = [], [], [], []
    of_idx = [0] * (4 * nregs0 + 1)
    if any(f & RF_OPQ for f in flags):
        vforms = c["_vforms"]
        form_lists = {}
        # every register a window can name is a row's read or write: intern first, then group
        kinds = (("raw", "waw", "war", "war_e") if verify
                 else ("RAW", "WAW", "WAR", "WAR_E"))
        for kb, kind in enumerate(kinds):
            for r in list(regs.names):
                form_lists[(kb, r)] = vforms(kind, r)
        nregs0 = len(regs.names)
        of_idx = []
        for kb, kind in enumerate(("raw", "waw", "war", "war_e")):
            for rid in range(nregs0):
                r = regs.names[rid]
                of_idx.append(len(of_cid))
                for ca, cqc, rws in form_lists.get((kb, r), ()):
                    rep = rws[0][0]
                    if kind == "raw":
                        of_cid.append(iid("rawc", rawca(r, rep)))
                        of_cid2.append(iid("sbc", sbca(r, rep)) if verify else -1)
                    elif kind == "waw":
                        of_cid.append(iid("wawc", depca("waw", r, rep)))
                        of_cid2.append(-1)
                    elif kind == "war":
                        of_cid.append(iid("warc", depca("war", r, rep)))
                        of_cid2.append(-1)
                    else:
                        of_cid.append(iid("ewarc", ewarca(rep)))
                        of_cid2.append(-1)
                    of_cq.append(_tok(toks, cqc))
                    flat = []
                    for cc, q in rws:
                        flat += [cc, q]
                    of_rows.append(flat)
        of_idx.append(len(of_cid))
    # floor_bound's rows: per register, the first row of each consumer key,
    # RAW readers then WAW writers, from the walk's own floor_bound tables
    rd, wr = ({}, {}) if unpruned else _bound_rows(c["_hb"])
    hb_rows = []
    for rid in range(nregs0):
        r = regs.names[rid]
        row = []
        for cc in rd.get(r, {}).values():
            a, b = rcid[(cc, r)]
            row += [0, cc, ids.id(("hbrc", a, b))]
        for cc in wr.get(r, {}).values():
            row += [1, cc, wcid[(cc, r)]]
        hb_rows.append(row)
    nregs = len(regs.names)
    if nregs != nregs0:
        raise Refused("shape: a register first seen after the forms")
    reg_kind = [_KIND_ID.get(kind_of(r), 0) for r in regs.names]
    hz = c["hz"]
    scal = [n, nregs, vs.path_passes(pe), -1 if hz is None else _int(hz),
            vs._ALWAYS, 1, len(ifkeys), int(xrd is not None), len(flt_tag),
            _int(vs.XU_ORDER_TRIES), int(unpruned),
            -1 if focus is None else _int(focus), int(check_spacing),
            int(c.get("compile_probe", False))]

    sec = {
        "RAW_MARKERS": _markers(c, regs.names) if verify else [],
        "ACTIVE_ROWS": _active_rows(c) if verify else [1] * n,
        "SCALARS": scal,
        "STALL": [_int(x) for x in stalls],
        "WRTDB": [w[2] for w in ctrls], "READB": [w[3] for w in ctrls],
        "WATDB": [w[4] for w in ctrls], "FLAGS": flags,
        "GUARD": rows["guard"], "GPRED": rows["gpred"], "EGRD": rows["egrd"],
        "CQ": rows["cq"], "CQS": rows["cqs"], "CRQ": rows["crq"],
        "CRQS": rows["crqs"], "CRQR": rows["crqr"], "CRQG": rows["crqg"],
        "CWR": rows["cwr"], "XRD": rows["xrd"], "IFK": rows["ifk"],
        "SBPID": rows["sbpid"],
        "R_RAWCID": [x for r in rawcid_l for x in r],
        "R_SBCID": [x for r in sbcid_l for x in r],
        "W_RAWPID": [x for r in rawpid_l for x in r],
        "W_WAWPID": [x for r in wawpid_l for x in r],
        "W_HBPID": [x for r in hbpid_l for x in r],
        "FSIG_ID": [iid("fs", full_sig[i]) for i in range(n)],
        "W_SBPID": [x for r in sbpid_l for x in r],
        "W_SBWPID": [x for r in sbwpid_l for x in r],
        "W_HBR_PID": [x for r in hbr_l for x in r],
        "W_HBW_PID": [x for r in hbw_l for x in r],
        "W_WAWCID": [x for r in wawcid_l for x in r],
        "W_WARCID": [x for r in warcid_l for x in r],
        "W_EWARCID": [x for r in ewarcid_l for x in r],
        "WR_WARPID": [x for r in warpid_l for x in r],
        "WR_EWARPID": [x for r in ewarpid_l for x in r],
        "REG_KIND": reg_kind, "IF_FLOOR": if_floor, "IF_MAX": if_max,
        "IF_BRK": if_brk, "ORD_ROW": ord_row, "FLT_TAG": flt_tag,
        "FWD_FLT": [x for r in fwd_flt for x in r],
        "BACK_FLT": [x for r in back_flt for x in r],
        "JUMPS": jumps, "JOPQ": [_int(x) for x in pe.je[1]],
        "OF_IDX": of_idx, "OF_CID": of_cid, "OF_CID2": of_cid2, "OF_CQ": of_cq,
    }
    for name, rws in (("READS", reads_l), ("WRITES", writes_l),
                      ("WREADS", wreads_l), ("PW", pw_l),
                      ("ORD_FORMS", ord_forms), ("FWD", fwd_rows),
                      ("BACK", back_rows), ("FLT", flt_sets),
                      ("OF_ROWS", of_rows), ("HB", hb_rows)):
        sec[name + "_OFF"], sec[name] = _csr(rws)
    head = [MAGIC, len(_SECTIONS)] + [0] * (2 * len(_SECTIONS))
    body = []
    pos = len(head)
    for k, name in enumerate(_SECTIONS):
        data = sec[name]
        head[2 + 2 * k] = pos + len(body)
        head[3 + 2 * k] = len(data)
        body.extend(data)
    return head + body, {"regs": regs.names, "ifkeys": ifkeys}


class RowArena:
    """Caller-owned structural row templates; no floor descriptions or answers.

    Register and token IDs are append-only. A packet freezes its decode tables,
    so extending this arena cannot change an already packed program. The caller
    owns the arena's retention scope and source/resource admission.
    """
    __slots__ = ("regs", "tokens", "guards", "rows")

    def __init__(self):
        self.regs, self.tokens, self.guards = _Tab(), _Tab(), _Tab()
        self.rows = {}


class PreparedVerifyPacket:
    """Caller-owned packets for one admitted, immutable verify context.

    The caller validates structural inputs and source receipts before reuse.
    Every invocation copies its packet and supplies its own timeline, focus,
    active queries and RAW markers. No callback or floor answer is retained.
    """
    __slots__ = ("arena", "_bases")

    def __init__(self):
        self.arena = RowArena()
        self._bases = {}

    def pack(self, c):
        import array

        dense = bool(c["focus"] is not None and c["check_spacing"]
                     and c["pe"].opq and c["needed_rawfl"])
        if dense not in self._bases:
            view = dict(c, focus=None, check_spacing=False, needed_rawfl=(),
                        active_rows=None, stalls=(1,) * len(c["metas"]),
                        compile_probe=False)
            values, decoded = pack(view, "verify") if dense else pack_compact(view, self.arena)
            self._bases[dense] = array.array("q", values), decoded
        base, decoded = self._bases[dense]
        values = array.array("q", base)

        def section(name):
            return 2 + 2 * _SECTIONS.index(name)

        scalar = values[section("SCALARS")]
        values[scalar + 11] = -1 if c["focus"] is None else _int(c["focus"])
        values[scalar + 12] = int(c["check_spacing"])
        values[scalar + 13] = int(c.get("compile_probe", False))
        stall = values[section("STALL")]
        count = len(c["metas"])
        if len(c["stalls"]) != count:
            raise Refused("bound: a prepared packet's timeline changed length")
        values[stall:stall + count] = array.array("q", (_int(s) for s in c["stalls"]))
        active = values[section("ACTIVE_ROWS")]
        values[active:active + count] = array.array("q", _active_rows(c))
        markers = _markers(c, decoded["regs"]) if c["needed_rawfl"] else []
        header = section("RAW_MARKERS")
        values[header], values[header + 1] = len(values), len(markers)
        values.extend(markers)
        return values, decoded


def _assemble(parts):
    head = [MAGIC, len(_SECTIONS)]
    body = []
    offset = 2 + 2 * len(_SECTIONS)
    for name in _SECTIONS:
        values = parts[name]
        head.extend((offset + len(body), len(values)))
        body.extend(values)
    return head + body


def pack_compact(c, arena=None):
    """Pack an unpruned verify walk using repeated structural row templates.

    Rust expands these sections into the dense ABI before running the same
    walk. Floor IDs refine semantic equivalence to (row, register); callbacks
    still read the actual row's live roles and laws. Every register and control
    state update remains present, including inactive floor-query rows.

    A focused spacing-check walk with opaque sources and RAW markers keeps
    the original dense semantic-form groups. A marker can rescue incidental
    grouped records, whose mismatched spacing the junction may reroute. Unit
    plans have no focus or markers when compiled and use the compact path.
    """
    unpruned, focus, check_spacing = _walk_options(c)
    if not unpruned:
        raise Refused("gate: compact rows require unpruned windows")
    n = len(c["metas"])
    if not n:
        return pack_verify(c)
    arena = RowArena() if arena is None else arena
    vs = _verify_schedule()
    gm, pe = c["gm"], c["pe"]
    chain = c.get("chain")
    chain = getattr(chain, "_chain", chain)
    if not vs._MemoChain.fits(chain, getattr(chain, "unsafe", None)):
        raise Refused("gate: compact rows require a stock pure floor chain")
    if focus is not None and check_spacing and pe.opq and c.get("needed_rawfl"):
        return pack(c, "verify")
    reg, toks, guards = arena.regs.id, arena.tokens, arena.guards
    groups, first, mapping, templates = {}, [], [], []
    held = vs.SAT_INTERLOCKED.get(vs._canon_arch(c["arch"]), frozenset())
    cq, cqs, crq, crqs, crqr, crqg, cwr, cwo = (c[k] for k in
        ("cq", "cqs", "crq", "crqs", "crqr", "crqg", "cwr", "cwo"))
    for i, meta in enumerate(c["metas"]):
        reads, writes, sk, root, bar = meta
        w, fs = c["ctrls"][i], c["full_sig"][i]
        wr = vs.war_reads(reads)
        if not (w[2] == 7 or 0 <= w[2] <= 5) or not (w[3] == 7 or 0 <= w[3] <= 5) \
                or not 0 <= w[4] <= 63:
            raise Refused("bound: a control word field out of range")
        key = (c["texts"][i], tuple(reads), tuple(writes), tuple(wr), sk, root, bar, fs,
               tuple(w[2:5]), gm.g[i], gm.never[i], gm.xl[i], gm.brk[i], tuple(gm.pw[i]),
               c["nosb"][i], c["skips"][i], c["rawnb"][i], c["wawnb"][i],
               c["e_bind"][i], c["e_grd"][i], c["e_late"][i], cwo[i],
               cq[i], cqs[i], crq[i], crqs[i], crqr[i], crqg[i], cwr[i],
               None if c["xrd"] is None else c["xrd"][i], fs.split(".", 1)[0] not in held)
        template = arena.rows.get(key)
        if template is None:
            flags = sum(flag for value, flag in (
                (c["nosb"][i], RF_NOSB), (c["skips"][i], RF_SKIP),
                (gm.never[i], RF_NEVER), (gm.xl[i], RF_XL), (gm.brk[i], RF_BRK),
                (c["rawnb"][i], RF_RAWNB), (c["wawnb"][i], RF_WAWNB),
                (c["e_bind"][i], RF_EBIND), (cwo[i], RF_CWO), (key[-1], RF_SATR)) if value)
            g = gm.g[i]
            if g is None:
                gr = gp = -1
            else:
                gr, gp = guards.id(g[0]), reg(g[1])
                if vs._kind(g[1]) == "UP":
                    flags |= RF_GUNI
            vals = (gr, gp, -1 if c["e_grd"][i] is None else reg(c["e_grd"][i]),
                    *(_tok(toks, value) for value in
                      (cq[i], cqs[i], crq[i], crqs[i], crqr[i], crqg[i], cwr[i])),
                    -1 if c["xrd"] is None or c["xrd"][i] is None else toks.id(c["xrd"][i]))
            template = (flags, vals, tuple(reg(r) for r in reads), tuple(reg(r) for r in writes),
                        tuple(reg(r) for r in wr), tuple(reg(r) for r in gm.pw[i]))
            arena.rows[key] = template
        dynamic = ((RF_END if i in pe.ends else 0) | (RF_SRC if i in pe.src else 0)
                   | (RF_OPQ if i in pe.opq else 0) | (RF_LAND if i in gm.land else 0))
        group = (id(template), dynamic)
        if group not in groups:
            groups[group] = len(first)
            first.append(i)
            templates.append((template, dynamic))
        mapping.append(groups[group])
    nt = len(first)
    parts = {name: [] for name in _SECTIONS}
    parts["STALL"] = [_int(s) for s in c["stalls"]]
    parts["HB"] = mapping
    parts["ACTIVE_ROWS"] = _active_rows(c)
    seen = set(c["full_sig"]) | {m[3] for m in c["metas"]}
    ifkeys = sorted(c["_ifp"].intersection(seen))
    ifkid = {k: i for i, k in enumerate(ifkeys)}
    for label, col in (("WRTDB", 2), ("READB", 3), ("WATDB", 4)):
        parts[label] = [c["ctrls"][i][col] for i in first]
    parts["FLAGS"] = [tpl[0] | dyn for tpl, dyn in templates]
    for col, label in enumerate(("GUARD", "GPRED", "EGRD", "CQ", "CQS", "CRQ", "CRQS",
                                 "CRQR", "CRQG", "CWR", "XRD")):
        parts[label] = [tpl[1][col] for tpl, dyn in templates]
    parts["SBPID"] = [-1] * nt
    for i in first:
        fs, root = c["full_sig"][i], c["metas"][i][3]
        pk = fs if fs in c["_ifp"] else root if root in c["_ifp"] else None
        parts["IFK"].append(-1 if pk is None else ifkid[pk])
    for label, col in (("READS", 2), ("WRITES", 3), ("WREADS", 4), ("PW", 5)):
        parts[label + "_OFF"], parts[label] = _csr(tpl[col] for tpl, dyn in templates)
    for k in ifkeys:
        parts["IF_FLOOR"].extend(_int(c["_ift"][k].floor_for(c["metas"][i][3])) for i in first)
    parts["IF_MAX"] = [_int(c["_ift"][k].max) for k in ifkeys]
    parts["IF_BRK"] = [_int(c["_ift"][k].brk) for k in ifkeys]
    parts["ORD_ROW"] = [i for i, forms in c["xor_"]]
    parts["ORD_FORMS_OFF"], parts["ORD_FORMS"] = _csr(
        [toks.id(f) for f in sorted(forms, key=repr)] for i, forms in c["xor_"])
    fids, tags, sets = {}, [], []

    def fid(s, d):
        value = pe.flt.get((s, d))
        if value is None:
            return -1
        identity = id(value)
        if identity not in fids:
            fids[identity] = len(tags)
            tag, keep = value
            tags.append({"regs": 0, "rows": 1, "outer": 2}[tag])
            sets.append([reg(v) for v in keep] if tag == "regs" else list(keep))
        return fids[identity]
    for i in range(n):
        for d in pe.fwd.get(i, ()):
            parts["FWD_OFF"].append(i)
            parts["FWD"].append(d)
            parts["FWD_FLT"].append(fid(i, d))
        for d in pe.back.get(i, ()):
            parts["BACK_OFF"].append(i)
            parts["BACK"].append(d)
            parts["BACK_FLT"].append(fid(i, d))
    parts["FLT_TAG"] = tags
    parts["FLT_OFF"], parts["FLT"] = _csr(sets)
    parts["JUMPS"] = [v for p, d in pe.je[0] for v in (p, d)]
    parts["JOPQ"] = sorted(pe.opq)
    parts["RAW_MARKERS"] = _markers(c, arena.regs.names)
    parts["REG_KIND"] = [_KIND_ID.get(vs._kind(r), 0) for r in arena.regs.names]
    hz = c["hz"]
    parts["SCALARS"] = [n, len(arena.regs.names), vs.path_passes(pe),
                        -1 if hz is None else _int(hz), vs._ALWAYS, 1, len(ifkeys),
                        int(c["xrd"] is not None), len(tags), _int(vs.XU_ORDER_TRIES), 1,
                        -1 if focus is None else _int(focus), int(check_spacing),
                        int(c.get("compile_probe", False)), nt]
    return _assemble(parts), {"regs": tuple(arena.regs.names), "ifkeys": tuple(ifkeys)}


_CB = ctypes.CFUNCTYPE(None, ctypes.c_int32, ctypes.c_int64,
                       ctypes.c_int64, ctypes.c_int64, ctypes.c_int32,
                       ctypes.c_int32, ctypes.POINTER(ctypes.c_int64))


def _slot(cb):
    """The ctypes callback: ``cb``'s answer written to the library's result
    slot as the last act; the library presets ERR, so an interrupted call
    refuses."""
    def adapter(kind, p, cc, r, clean, ch, out):
        out[0] = cb(kind, p, cc, r, clean, ch)
    return adapter


class _Unraisable:
    """Exceptions ctypes could not carry out of a callback while the library
    runs; ``reraise`` re-raises a KeyboardInterrupt/SystemExit afterwards."""

    def __enter__(self):
        self.seen = []
        self._old = sys.unraisablehook

        def hook(u):
            self.seen.append(u.exc_value)
        sys.unraisablehook = hook
        return self

    def __exit__(self, *exc):
        sys.unraisablehook = self._old
        return False

    def reraise(self):
        for x in self.seen:
            if isinstance(x, BaseException) and not isinstance(x, Exception):
                raise x


PROF_KINDS = {}


def _timed_cb(cb):
    """``cb`` with its time per kind in PROF_KINDS (STALLWALK_PROF)."""
    if not os.environ.get("STALLWALK_PROF"):
        return cb
    import time

    def g(kind, *a):
        t0 = time.perf_counter()
        try:
            return cb(kind, *a)
        finally:
            n, s = PROF_KINDS.get(kind, (0, 0.0))
            PROF_KINDS[kind] = (n + 1, s + time.perf_counter() - t0)
    return g


def _reraise(fail):
    """A KeyboardInterrupt or SystemExit a floor callback caught, raised now
    (never a silent Python rerun)."""
    for x in fail:
        if isinstance(x, BaseException) and not isinstance(x, Exception):
            raise x


def _callback(c, regnames, fail):
    """The floor callback over verify_kernel's live floor functions."""
    metas, full_sig = c["metas"], c["full_sig"]
    raw_fl, dep_fl, sb_law = c["_raw_fl"], c["_dep_fl"], c["_sb_law"]
    floor_of, sbw_law = c["_floor_of"], c["_sbw_law"]
    warw_fl, ewar_fl, arch = c["_warw_fl"], c["_ewar_fl"], c["arch"]
    vs = _verify_schedule()

    def cb(kind, p, cc, r, clean, ch):
        try:
            if kind == K_SATW:
                # does this saturated WAW refuse (SAT_MMA_TRAIN, the MMA overwriters): 0 / 1
                return int(bool(vs._sat_waw_refuses(arch, full_sig[p],
                                                     full_sig[cc])))
            rn = regnames[r]
            clean = bool(clean)
            if kind == K_HBF_RAW:
                v = floor_of("raw", p, rn, cc, clean)
            elif kind == K_HBF_WAW:
                v = floor_of("waw", p, rn, cc, clean)
            elif kind == K_LAW:
                v = sb_law(p, cc, rn)
            elif kind == K_SBW:
                v = sbw_law(p, cc, rn)
            else:
                e = (0, metas[p][2], full_sig[p], 7, 0, p, None)
                if kind == K_RAW:
                    v = raw_fl(e, rn, cc, clean)
                elif kind == K_WAW:
                    v = dep_fl("waw", e, rn, cc, clean)
                elif kind == K_WARO:
                    v = dep_fl("war", e, rn, cc, clean)
                elif kind == K_WARW:
                    # the walk's own call (verify_kernel's WAR check)
                    v = warw_fl(p, rn, cc, clean)
                elif kind == K_EWAR:
                    v = ewar_fl(p, rn, cc, clean)
                else:
                    fail.append("bad kind %r" % (kind,))
                    return ERR
            if v is None:
                return NONE
            if type(v) is not int or not -(1 << 40) < v < (1 << 40):
                fail.append("not a small int: %r" % (v,))
                return ERR
            return v
        except Exception as ex:   # noqa: BLE001 -- the call refuses
            fail.append("%s: %s" % (type(ex).__name__, ex))
            return ERR
        except BaseException as ex:   # Ctrl-C, exit: raised once back
            fail.append(ex)
            return ERR
    return _CB(_slot(_timed_cb(cb)))


class VerifyOut:
    """The native answer: per pass its records, the path refusal and the
    opaque scan's records, each (rec, producer, route)."""
    __slots__ = ("passes", "path", "opaque", "asked", "secs", "cb_secs",
                 "bounds")


PLAN_BASE = 1 << 50


class NativePlan:
    """An immutable floor-free candidate stream, with no context or callbacks.

    The caller must validate the structural metadata's source receipt before
    reusing a plan. Floors remain live: select returns every required query,
    including queries from older path passes whose hazards are no longer kept.
    """
    __slots__ = ("_data", "_records", "_routes", "_queries", "_route_cache", "_weights",
                 "regs", "ifkeys", "stalls", "check_spacing", "path", "asked", "secs")

    def __init__(self, data, dec, stalls, check_spacing, secs):
        import array
        self._data = array.array("q")
        self._data.frombytes(data)
        values = memoryview(self._data).toreadonly()
        if len(values) < 5:
            raise Refused("layout: short native plan")
        path, asked, nrec, nrt, _cb_ns = values[:5]
        end = 5 + 9 * nrec
        tail = end + 3 * nrt
        if nrec < 0 or nrt < 1 or tail >= len(values):
            raise Refused("layout: native plan records or routes")
        self._records, self._routes = values[5:end], values[end:tail]
        bounds = values[tail]
        tail += 1 + 3 * bounds
        if bounds < 0 or tail >= len(values):
            raise Refused("layout: native plan bounds")
        nqueries = values[tail]
        if nqueries < 0 or len(values) != tail + 1 + 7 * nqueries:
            raise Refused("layout: native plan queries")
        self._queries = values[tail + 1:]
        self._route_cache = {0: None}
        self.regs, self.ifkeys = tuple(dec["regs"]), tuple(dec["ifkeys"])
        self.stalls, self.check_spacing = tuple(stalls), bool(check_spacing)
        self._weights = array.array("q", self.stalls)
        self.path, self.asked, self.secs = bool(path), asked, secs
        for i in range(1, nrt):
            parent, s, d = self._routes[3 * i:3 * i + 3]
            if not 0 <= parent < i or not (0 <= s < len(stalls) and 0 <= d < len(stalls)):
                raise Refused("layout: native plan route")

    def query(self, uid):
        """(kind, producer, consumer, register name, clean, chain) for a UID."""
        index = uid - PLAN_BASE
        if not 0 <= index < len(self._queries) // 7:
            raise Refused("layout: unknown native plan query")
        kind, p, c, r, clean, chain, saved_uid = self._queries[7 * index:7 * index + 7]
        if saved_uid != uid or not 0 <= r < len(self.regs):
            raise Refused("layout: invalid native plan query")
        return kind, p, c, self.regs[r], bool(clean), chain

    def record(self, offset):
        """Nine packed fields at a selected record offset, in original order."""
        if offset < 0 or offset % 9 or offset + 9 > len(self._records):
            raise Refused("layout: invalid native plan record offset")
        return tuple(self._records[offset:offset + 9])

    def route(self, index):
        """Decode a parent-linked route without changing the recursion limit."""
        if not 0 <= index < len(self._routes) // 3:
            raise Refused("layout: invalid native plan route index")
        todo = []
        while index not in self._route_cache:
            todo.append(index)
            index = self._routes[3 * index]
        result = self._route_cache[index]
        for index in reversed(todo):
            _parent, s, d = self._routes[3 * index:3 * index + 3]
            result = self._route_cache[index] = (result, (s, d))
        return result

    def select(self, row, active_rows=None, needed_rawfl=()):
        """(record offsets, ordered query UIDs, last pass) for this focus.

        Markers are (producer row, consumer row, register name), using row
        indices rather than addresses. An inactive opaque foreign consumer is
        retained when its producer and transfer source are active.
        """
        import array
        lib, why = LIB.load()
        if lib is None or not LIB.live_ok():
            raise Refused(why or "patched: a ported function changed")
        row = _int(row)
        n = len(self.stalls)
        if not 0 <= row < n:
            raise Refused("bound: a plan focus outside its rows")
        active = array.array("q", (1 if active_rows is None or i in active_rows else 0 for i in range(n)))
        r2i = {r: i for i, r in enumerate(self.regs)}
        marks = array.array("q", (v for p, c, r in needed_rawfl for v in (_int(p), _int(c), r2i[r])))
        weights, data = self._weights, self._data
        ip = ctypes.POINTER(ctypes.c_int64)
        fn = lib.stallwalk_plan_filter
        fn.argtypes = [ip, ctypes.c_size_t, ctypes.c_int64, ip, ctypes.c_size_t,
                       ip, ctypes.c_size_t, ip, ctypes.c_size_t, ctypes.c_int32,
                       ctypes.POINTER(ip), ctypes.POINTER(ctypes.c_size_t)]
        fn.restype = ctypes.c_int32
        out, size = ip(), ctypes.c_size_t()
        buffers = [ctypes.cast(a.buffer_info()[0], ip) for a in (data, active, marks, weights)]
        code = fn(buffers[0], len(data), row, buffers[1], len(active), buffers[2], len(marks),
                  buffers[3], len(weights), int(self.check_spacing), ctypes.byref(out), ctypes.byref(size))
        if code:
            raise Refused("shape: native plan selection refused")
        try:
            result = out[:size.value]
        finally:
            lib.stallwalk_free(out, size.value, None, 0)
        nr, nq, last = result[:3]
        if nr < 0 or nq < 0 or len(result) != 3 + nr + nq:
            raise Refused("layout: native plan selection output")
        return result[3:3 + nr], result[3 + nr:], last


def compile_verify(c):
    """(NativePlan, None), or (None, why), without evaluating any floor.

    Only unpruned verify state is floor-independent. The plan records saturated
    candidates too; its evaluator must reapply the ordinary saturation rules.
    Loops, contracts and supplemental laws remain the caller's existing footer.
    """
    if not _walk_options(c)[0]:
        return None, "gate: floor-free plans require unpruned windows"
    lib, why = LIB.load()
    if lib is None:
        return None, why
    if not LIB.live_ok():
        return None, "patched: a ported function changed"
    view = dict(c, compile_probe=True)
    fail = []
    try:
        st0 = _state(view)
        prepared = c.get("prepared_packet")
        ints, dec = (prepared.pack(view) if prepared is not None
                     else pack_compact(view, c.get("row_arena")))
        # Compile mode must not call Python, including saturation callbacks.
        def unexpected(*args):
            fail.append("a floor callback ran while compiling a plan")
            return ERR
        cb = _CB(_slot(unexpected))
        plan = _run_verify(lib, ints, dec, cb, view, fail)
        if _state(view) != st0 or not LIB.live_ok():
            return None, "patched: source state changed while compiling a plan"
        return plan, None
    except Refused as ex:
        return None, str(ex)
    except Exception as ex:   # noqa: BLE001 -- unsupported packing shape
        return None, "native plan packing failed: %s: %s" % (type(ex).__name__, ex)


def verify_walk(c, *, compact=False):
    """(VerifyOut, None) or (None, why)."""
    lib, why = LIB.load()
    if lib is None:
        return None, why
    if not LIB.live_ok():
        return None, "patched: a ported function changed"
    why = _bound_fns(c, True)
    if why:
        return None, why
    fail = []
    try:
        import time
        t0 = time.perf_counter()
        st0 = _state(c)
        prepared = c.get("prepared_packet") if compact else None
        if prepared is not None:
            ints, dec = prepared.pack(c)
        else:
            ints, dec = (pack_compact(c, c.get("row_arena")) if compact else pack_verify(c))
        cb = _callback(c, dec["regs"], fail)
        t1 = time.perf_counter()
        out = _run_verify(lib, ints, dec, cb, c, fail)
        if _state(c) != st0 or not LIB.live_ok():
            return None, ("patched: a floor callback changed a table or flag "
                          "the walk read, mid-call")
        if os.environ.get("STALLWALK_PROF"):
            print("stallwalk verify: pack %.3fs, run+rebuild %.3fs (call %.3fs, "
                  "of it callbacks %.3fs; floors asked %d) by kind %s" % (
                      t1 - t0, time.perf_counter() - t1, out.secs,
                      out.cb_secs, out.asked, _prof_kinds()), file=sys.stderr)
    except Refused as e:
        return None, str(e)
    except Exception as e:   # noqa: BLE001 -- a fact the packer cannot encode
        return None, "native packing failed: %s: %s" % (type(e).__name__, e)
    if mode().startswith("shadow"):
        # outside the try: a shadow-strict mismatch raises, never reads as a refusal
        fb = _py_bound(c)
        check_bounds("verify_kernel", c, [(p, r, v, fb(p, r)) for p, r, v in out.bounds])
        _check_slots("verify_kernel", c, lib, ints, cb, fail)
    return out, None


def _run_verify(lib, ints, dec, cb, c, fail):
    import array
    f = lib.stallwalk_verify
    f.restype = ctypes.c_int32
    f.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, _CB,
                  ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
                  ctypes.POINTER(ctypes.c_size_t),
                  ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                  ctypes.POINTER(ctypes.c_size_t)]
    lib.stallwalk_free.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
    arr = ints if isinstance(ints, array.array) else array.array("q", ints)
    buf, _n = arr.buffer_info()
    p_ints = ctypes.POINTER(ctypes.c_int64)()
    p_str = ctypes.POINTER(ctypes.c_uint8)()
    n_ints = ctypes.c_size_t()
    n_str = ctypes.c_size_t()
    import time
    t0 = time.perf_counter()
    with _Unraisable() as unr:
        code = f(ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), len(arr), cb,
                 ctypes.byref(p_ints), ctypes.byref(n_ints), ctypes.byref(p_str),
                 ctypes.byref(n_str))
    secs = time.perf_counter() - t0
    if unr.seen:
        lib.stallwalk_free(p_ints, n_ints.value, p_str, n_str.value)
        unr.reraise()
        raise Refused("callback: an exception escaped a floor callback (%s)"
                      % type(unr.seen[0]).__name__)
    try:
        _reraise(fail)
        s = ctypes.string_at(p_str, n_str.value) if n_str.value else b""
        if code != 0:
            # the library's own reason leads ("callback:", "shape:", ...)
            raise Refused("%s%s" % (
                s.decode(errors="replace") if code == -1
                else "native walk panicked (%d)" % code,
                (" (%s)" % fail[0]) if fail else ""))
        if c.get("compile_probe"):
            data = ctypes.string_at(p_ints, n_ints.value * 8)
            return NativePlan(data, dec, c["stalls"], _walk_options(c)[2], secs)
        v = p_ints[:n_ints.value]
    finally:
        lib.stallwalk_free(p_ints, n_ints.value, p_str, n_str.value)
    path, asked, nrec, nrt, cb_ns = v[:5]
    recs = v[5:5 + 9 * nrec]
    rts = v[5 + 9 * nrec:5 + 9 * nrec + 3 * nrt]
    at = 5 + 9 * nrec + 3 * nrt
    bnd = v[at + 1:at + 1 + 3 * v[at]]
    routes = [None] * nrt

    def route(k):
        todo = []
        while k and routes[k] is None:
            todo.append(k)
            parent = rts[3 * k]
            if not 0 <= parent < k:
                raise Refused("layout: native walk route parent")
            k = parent
        result = routes[k]
        for k in reversed(todo):
            _parent, s_, d_ = rts[3 * k:3 * k + 3]
            result = routes[k] = (result, (s_, d_))
        return result
    full_sig, addrs = c["full_sig"], c["addrs"]
    regnames, ifkeys = dec["regs"], dec["ifkeys"]
    out = VerifyOut()
    out.passes, out.opaque, out.path, out.asked = [], [], bool(path), asked
    out.secs = secs
    out.cb_secs = cb_ns / 1e9
    out.bounds = [(bnd[k], regnames[bnd[k + 1]], bnd[k + 2])
                  for k in range(0, len(bnd), 3)]
    for k in range(nrec):
        kind, row, prod, r, sp, fl, rt, key, pas = recs[9 * k:9 * k + 9]
        if kind == 3:
            rec = ("bar", addrs[row], ifkeys[key], full_sig[row], "", sp, fl)
        else:
            rec = (REC_KINDS[kind], addrs[row], full_sig[prod], full_sig[row],
                   regnames[r], sp, fl)
        item = (rec, prod, route(rt))
        if pas < 0:
            out.opaque.append(item)
        else:
            while len(out.passes) <= pas:
                out.passes.append([])
            out.passes[pas].append(item)
    return out


def _repair_callback(c, regnames, fail):
    """The floor callback over repair_schedule's live floor functions."""
    erep, raw_m, dep_m = c["erep"], c["_raw_m"], c["_dep_m"]
    floor_of, ewar_fl = c["_floor_of"], c["_ewar_fl"]

    def cb(kind, p, cc, r, clean, ch):
        try:
            rn = regnames[r]
            clean = bool(clean)
            if kind == K_HBF_RAW:
                v = floor_of("raw", p, rn, cc, clean)
            elif kind == K_HBF_WAW:
                v = floor_of("waw", p, rn, cc, clean)
            elif kind == K_RAW:
                v = raw_m(erep(p), rn, cc, clean)
            elif kind == K_WAW:
                v = dep_m("waw", erep(p), rn, cc, clean)
            elif kind == K_WARO:
                v = dep_m("war", erep(p), rn, cc, clean)
            elif kind == K_EWAR:
                v = ewar_fl(p, rn, cc, clean)
            else:
                fail.append("bad kind %r" % (kind,))
                return ERR
            if v is None:
                return NONE
            if type(v) is not int or not -(1 << 40) < v < (1 << 40):
                fail.append("not a small int: %r" % (v,))
                return ERR
            return v
        except Exception as ex:   # noqa: BLE001 -- the call refuses
            fail.append("%s: %s" % (type(ex).__name__, ex))
            return ERR
        except BaseException as ex:   # Ctrl-C, exit: raised once back
            fail.append(ex)
            return ERR
    return _CB(_slot(_timed_cb(cb)))


_RKIND = ("RAW", "WAW", "WAR")
_KNAMES = ("raw", "waw", "warw", "ewar", "law", "-", "waro", "hb_raw",
           "hb_waw", "sbw", "satw")


def _prof_kinds():
    out = {_KNAMES[k]: "%d/%.2fs" % v for k, v in sorted(PROF_KINDS.items())}
    PROF_KINDS.clear()
    return out


class RepairWalk:
    """repair_schedule's native walk for one call: ``round`` per round."""

    def __init__(self, lib, h, cb, dec, fail):
        self.lib, self.h, self.cb, self.dec, self.fail = lib, h, cb, dec, fail
        self.out = (ctypes.c_int64 * 16)()
        self.cap = 4096
        self.hops = (ctypes.c_int64 * (2 * self.cap))()
        self.asked = 0
        self.cb_secs = 0.0
        self.secs = 0.0
        self.rounds = 0
        self.pack_secs = 0.0
        self.fb = None  # shadow: a Python floor_bound, asked in turn
        self.nb = 0  # the walk's bounds checked so far
        self.walked_rows = 0  # rows its walks visited, as of the last round (ABI 9)

    def round(self, preds, rlo, skipped_last):
        """((viol, vbrk, pass, row, walked), None) or (None, why), the handle
        spent after a refusal. Only stalls from the lowest raised row ``rlo``
        on are re-sent."""
        if self.h is None:
            return None, "spent"
        import array
        import time
        t0 = time.perf_counter()
        lo = 0 if rlo is None else rlo
        tail = preds[lo:] if rlo is not None else ()
        # never a null buffer: an empty array.array has one
        arr = array.array("q", tail or (0,))
        buf, _n = arr.buffer_info()
        with _Unraisable() as unr:
            code = self.lib.stallwalk_repair_round(
                self.h, ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)),
                len(tail), -1 if rlo is None else rlo, int(bool(skipped_last)),
                self.out, self.hops, self.cap)
        # the rows this round visited count even when the round refuses below and the Python walk
        # takes over (a panic loses the walk's state, so its round keeps the last count)
        rows = self.lib.stallwalk_repair_rows(self.h)
        if rows >= 0:
            self.walked_rows = rows
        if unr.seen:
            self.close()
            unr.reraise()
            return None, ("callback: an exception escaped a floor callback "
                          "(%s)" % type(unr.seen[0]).__name__)
        self.secs += time.perf_counter() - t0
        self.rounds += 1
        try:
            _reraise(self.fail)
        except BaseException:
            self.close()
            raise
        if code == 0 and (_state(self.ctx) != self.st0 or not LIB.live_ok()):
            self.close()
            return None, ("patched: a floor callback changed a table or flag "
                          "the walk read, mid-call")
        if code != 0:
            self.close()
            if code == -1:
                kind = ("callback:", "shape:", "layout:", "refused:", "regpass:")[
                    max(1, min(5, self.out[0])) - 1]
                return None, "%s native round refused%s" % (
                    kind, (" (%s)" % self.fail[0]) if self.fail else "")
            return None, "native walk panicked (%d)" % code
        o = self.out
        self.asked, self.cb_secs = o[14], o[15] / 1e9
        if self.fb is not None:
            self._check_new_bounds()
        if not o[0]:
            return (None, False, o[10], o[11], bool(o[12])), None
        route = None
        for k in range(o[13]):
            route = (route, (self.hops[2 * k], self.hops[2 * k + 1]))
        kind = o[4]
        regs, ifkeys = self.dec["regs"], self.dec["ifkeys"]
        if kind == 3:
            v = (o[1], o[2], o[3], ifkeys[o[5]], "", o[7], route)
        else:
            v = (o[1], o[2], o[3], _RKIND[kind], regs[o[6]], o[7], route)
        return (v, bool(o[9]), o[10], o[11], bool(o[12])), None

    def _check_new_bounds(self):
        f = self.lib.stallwalk_repair_bounds
        f.restype = ctypes.c_int64
        f.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                      ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
        cap = 256
        buf = (ctypes.c_int64 * (3 * cap))()
        regs = self.dec["regs"]
        got = []
        while True:
            total = f(self.h, self.nb, buf, cap)
            if total == -2:
                _bound_differs("repair_schedule", self.ctx,
                               "native panic in stallwalk_repair_bounds")
                return
            if total < 0:
                return
            k = min(cap, total - self.nb)
            for x in range(k):
                p, r, v = buf[3 * x], regs[buf[3 * x + 1]], buf[3 * x + 2]
                got.append((p, r, v, self.fb(p, r)))
            self.nb += k
            if self.nb >= total:
                break
        check_bounds("repair_schedule", self.ctx, got)

    def close(self):
        if self.h is not None:
            self.lib.stallwalk_repair_free(self.h)
            self.h = None
            if os.environ.get("STALLWALK_PROF"):
                print("stallwalk repair: pack %.3fs, %d rounds %.3fs (of it "
                      "callbacks %.3fs; floors asked %d) by kind %s" % (
                          self.pack_secs, self.rounds, self.secs, self.cb_secs,
                          self.asked, _prof_kinds()), file=sys.stderr)

    def __del__(self):
        try:
            self.close()
        except Exception:   # noqa: BLE001 -- interpreter shutdown
            pass


def repair_start(c):
    """(RepairWalk, None) or (None, why), from repair_schedule's context."""
    lib, why = LIB.load()
    if lib is None:
        return None, why
    if not LIB.live_ok():
        return None, "patched: a ported function changed"
    why = _bound_fns(c, False)
    if why:
        return None, why
    fail = []
    import time
    t0 = time.perf_counter()
    try:
        st0 = _state(c)
        ints, dec = pack(c, "repair")
        cb = _repair_callback(c, dec["regs"], fail)
    except Refused as e:
        return None, str(e)
    except Exception as e:   # noqa: BLE001 -- a fact the packer cannot encode
        return None, "native packing failed: %s: %s" % (type(e).__name__, e)
    import array
    f = lib.stallwalk_repair_new
    f.restype = ctypes.c_void_p
    f.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, _CB]
    lib.stallwalk_repair_round.restype = ctypes.c_int32
    lib.stallwalk_repair_round.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
        ctypes.c_int64, ctypes.c_int32, ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t]
    lib.stallwalk_repair_free.argtypes = [ctypes.c_void_p]
    lib.stallwalk_repair_rows.restype = ctypes.c_int64
    lib.stallwalk_repair_rows.argtypes = [ctypes.c_void_p]
    arr = array.array("q", ints)
    buf, _n = arr.buffer_info()
    h = f(ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), len(arr), cb)
    if not h:
        return None, "native walk refused the packed kernel"
    rw = RepairWalk(lib, h, cb, dec, fail)
    rw.ctx, rw.st0 = c, st0
    rw.pack_secs = time.perf_counter() - t0
    if mode().startswith("shadow"):
        # the shadow checks every native bound against a Python floor_bound in order
        rw.fb = _py_bound(c)
        _check_slots("repair_schedule", c, lib, ints, cb, fail)
    return rw, None


def _bound_rows(hb):
    """floor_bound's (rd, wr) for ``bound``: register -> consumer key -> first row."""
    cells = dict(zip(hb.__code__.co_freevars, hb.__closure__))
    return cells["rd"].cell_contents, cells["wr"].cell_contents


def _nested(code, name):
    """The one code object named ``name`` nested in ``code``, or None."""
    found = []
    todo = [code]
    while todo:
        co = todo.pop()
        for k in co.co_consts:
            if isinstance(k, types.CodeType):
                if k.co_name == name:
                    found.append(k)
                todo.append(k)
    return found[0] if len(found) == 1 else None


#: floor_bound's parts in each walk's context: (key, maker's name, "host" or "fb")
_BOUND_FNS = {
    True: (("_floor_of", "_floor_of", "host"), ("_ckey", "_ckey", "host"),
           ("_pkey", "_pkey", "host"), ("_hb", "bound", "fb")),
    False: (("_floor_of", "_hb_floor", "host"), ("_ckey", "_hb_ckey", "host"),
            ("_pkey", "_hb_pkey", "host"), ("_hb", "bound", "fb")),
}


def _bound_fns(c, verify):
    """None, or why the context's floor_bound parts are not the stamped
    functions' own closures (the native bound ports them)."""
    # These helpers are never read when every window is kept.
    if verify and _walk_options(c)[0]:
        return None
    vs = _verify_schedule()
    host = vs.verify_kernel if verify else _predict_stall().repair_schedule
    for key, name, where in _BOUND_FNS[verify]:
        src = (host if where == "host" else vs.floor_bound).__code__
        want = _nested(src, name)
        if want is None or getattr(c.get(key), "__code__", None) is not want:
            return "patched: %s is not %s's own %s" % (
                key, "floor_bound" if where == "fb" else host.__name__, name)
    # the bound's own floor_of and producer key must be the context's
    hb = c["_hb"]
    cells = dict(zip(hb.__code__.co_freevars, hb.__closure__ or ()))
    for free, key in (("floor_of", "_floor_of"), ("pkey", "_pkey")):
        cell = cells.get(free)
        try:
            same = cell is not None and cell.cell_contents is c[key]
        except ValueError:   # an empty cell
            same = False
        if not same:
            return "patched: _hb's %s is not the walk's %s" % (free, key)
    return None


def _py_bound(c):
    """A fresh floor_bound over the walk's own floor_of and keys (the shadow's
    reference)."""
    return _verify_schedule().floor_bound(c["metas"], c["_floor_of"],
                                          c["_ckey"], c["_pkey"])


def _slots_native(lib, ints, cb, fail, nslots):
    """(native bounds of the first slots, None) when all are answered, else
    (those answered, why); "callback:" marks a floor the native bound refuses."""
    import array
    f = lib.stallwalk_bounds
    f.restype = ctypes.c_int32
    f.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, _CB,
                  ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
                  ctypes.POINTER(ctypes.c_size_t)]
    arr = array.array("q", ints)
    buf, _n = arr.buffer_info()
    out = (ctypes.c_int64 * max(1, nslots))()
    done = ctypes.c_size_t()
    with _Unraisable() as unr:
        code = f(ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), len(arr),
                 cb, out, nslots, ctypes.byref(done))
    k = min(done.value, nslots)
    if unr.seen:
        # the slots answered before it are compared still
        unr.reraise()
        return list(out[:k]), "callback: an exception escaped a floor callback"
    _reraise(fail)
    vals = list(out[:k])
    if code == 0 and k == nslots:
        return vals, None
    if code == -1 and fail:
        return vals, "callback: the per-slot bounds refused (%s)" % fail[0]
    return vals, "the per-slot bounds refused (%d) after %d of %d slots" % (
        code, k, nslots)


def slot_bounds(c, verify):
    """[(row, register, native bound, Python bound)] per write slot, each side
    with its own memo, asked in the same order; refused on an unanswered slot."""
    lib, why = LIB.load()
    if lib is None:
        raise Refused(why)
    fail = []
    ints, dec = pack(c, "verify" if verify else "repair")
    cb = (_callback if verify else _repair_callback)(c, dec["regs"], fail)
    got, why = _slots(c, lib, ints, cb, fail)
    if why:
        raise Refused(why)
    return got


def _slots(c, lib, ints, cb, fail):
    """([(row, register, native, Python)] answered, why the rest were not)."""
    metas = c["metas"]
    slots = [(p, r) for p in range(len(metas)) for r in metas[p][1]]
    nat, why = _slots_native(lib, ints, cb, fail, len(slots))
    fb = _py_bound(c)
    return [(p, r, v, fb(p, r)) for (p, r), v in zip(slots, nat)], why


def _check_slots(site, c, lib, ints, cb, fail):
    got, why = _slots(c, lib, ints, cb, fail)
    # compare the slots answered before a refusal too
    check_bounds(site + ":slots", c, got)
    if why is None:
        return
    if why.startswith("callback:"):
        # a floor the walks refuse too (a walk that asks it refuses)
        del fail[:]
        return
    _bound_differs(site + ":slots", c, why)


def check_bounds(site, c, got):
    """The shadow's bound check: each native and Python bound agree in value
    and type."""
    bad = [(p, r, v, w) for p, r, v, w in got if type(w) is not int or v != w]
    if bad:
        _bound_differs(site, c, "%d of %d bounds differ, first %r" % (
            len(bad), len(got), bad[0]))


def _bound_differs(site, c, detail):
    p = native_lib.save_repro("stallwalk_bound_" + site.replace(":", "_"),
                              {"detail": detail})
    print("stallwalk shadow (%s): floor_bound: %s; repro: %s"
          % (site, detail, p), file=sys.stderr)
    if mode() == "shadow-strict":
        raise AssertionError("stallwalk shadow-strict: %s floor_bound: %s"
                             % (site, detail))


def note(mode_, site, why):
    STATS.note(mode_, site, why)


def report_mismatch(site, py, nat, inputs):
    p = native_lib.save_repro("stallwalk_" + site, inputs)
    first = next((k for k, (a, b) in enumerate(zip(py, nat)) if a != b),
                 min(len(py), len(nat)))
    print("stallwalk shadow (%s): native differs from the Python walk at record "
          "%d (python %d records, native %d); inputs: %s"
          % (site, first, len(py), len(nat), p), file=sys.stderr)


if __name__ == "__main__":
    # --stamp: print the sha the crate's REF_SHA must hold; --write: write it
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sha = LIB.ref_sha()
    if "--write" in sys.argv:
        (CRATE / "REF_SHA").write_text(sha + "\n")
        print("wrote %s: %s" % (CRATE / "REF_SHA", sha))
    else:
        print(sha)
