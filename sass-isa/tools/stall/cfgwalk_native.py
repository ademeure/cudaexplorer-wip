"""The native cfg walk of verify_barriers (Rust: sass-isa/native/cfgwalk).

The Python walk (verify_barriers._cfg_walk) is the reference; the native walk
is the product default when its library loads and is stamped. This module packs what the walk reads into one int64 array (_SECTIONS), runs
the library through ctypes and returns the same Hazard tuples in the same
order (docs/perf/NATIVE_WALKS.md).

VB_NATIVE_WALK: 0 Python; unset, 1 or auto native, with Python answering any
call it refuses; shadow runs both and reports differences on stderr;
shadow-strict raises on one. VB_NATIVE_LIB names the library, else the
monorepo sibling's target/release build. The library runs only while its ABI
and port stamp (REF_SHA, the sha256 of the ported Python code, written by
``--write``) match, so changing or patching a ported function turns it off.
The stamp hashes each function's syntax tree (native_lib.canon_source), so an
edit to a comment, a docstring or the line wrapping keeps it."""
import collections
import ctypes
import hashlib
import os
import sys
import threading
from pathlib import Path

import native_lib

ABI = 4          # 4: multi-file src_hash replacing cfgwalk_src
MAGIC = 0x5642_4346_4757_4B31
_SECTIONS = (
    "SCALARS", "ROW_ROOT", "ROW_GRP", "ROW_WRTDB", "ROW_READB", "ROW_WATDB",
    "ROW_STALL", "ROW_GUARD", "ROW_PW", "ROW_FLAGS", "ROW_OPTOK", "ROW_LANE_A",
    "ROW_LANE_B", "ROW_DB_SB", "ROW_DB_CNT", "ROW_CALLT", "ROW_SCOPE",
    "READS_OFF", "READS", "WRITES_OFF", "WRITES", "RREGS_OFF", "RREGS",
    "XRD_OFF", "XRD", "DBBARE_OFF", "DBBARE", "JT_OFF", "JT",
    "SCOPE_ROWS_OFF", "SCOPE_ROWS", "SCOPE_READS_OFF", "SCOPE_READS",
    "SCOPE_EXITS", "REG_FLAGS", "REG_RCLS", "REG_READERS", "WRITERS_OFF",
    "WRITERS", "GUARD_NEG", "GUARD_FLAGS", "GUARD_PRED", "ROOT_FLAGS",
    "GRP_WQ", "GRP_RQ", "GRP_FLAGS", "Q_FLAGS", "WAR_FLOOR", "WELIDE",
    "STARTS", "ENDS", "BLOCK_OF", "EDGES_OFF", "EDGES", "ENTRIES",
    "CLASS_CHARGE", "ROOT_NAME_OFF", "REG_NAME_OFF")
NO_FLOOR = -(1 << 63)

# row flags (the crate's RF_*)
RF_UNSB_RD, RF_VL_W, RF_GRCOV, RF_XU_RC_READER, RF_XU_RC_COVERER = 1, 2, 4, 8, 16
RF_CONVERT_HOLDS, RF_EXIT, RF_LANE, RF_DB_COUNTED, RF_DB_BARE = 32, 64, 128, 256, 512
RF_SYNC_IMM, RF_SYNC_DEFER, RF_SYNC_LDS = 1 << 10, 1 << 11, 1 << 24
RF_RET, RF_CALL, RF_BREAK, RF_BRXJMX = 1 << 12, 1 << 13, 1 << 14, 1 << 15
RF_UNK_ROWS, RF_UNK_RETS, RF_UNK_UNPROVEN = 1 << 16, 1 << 17, 1 << 18
RF_UNK_BSYNC, RF_UNK_CALLS, RF_UNK_ABS_RETURNS = 1 << 19, 1 << 20, 1 << 21
RF_HAS_RW, RF_JT, RF_HELD_SYNCS = 1 << 22, 1 << 23, 1 << 25
RF_CALL_NORET = 1 << 26   # a CALL into code that reaches no RET: a jump
_RCLS = ("UR", "UP", "P", "B", "R")

#: Functions the Rust re-implements, and war_floor, whose matrix the packer builds from its two
#: parts: their sources are the port stamp, and a monkeypatched one turns the native walk off.
PORTED = (
    "_cfg_walk", "_cfg_sim_block", "_cfg_retire", "_cfg_seq", "_cfg_unmarked", "_cfg_freeze",
    "_cfg_thaw", "_CfgJoinAcc", "_cfg_unsb_push", "_push_read", "_exit_uniform", "_Touchable",
    "_shared_store_sync", "_sts_hold", "counted_drain", "_completes_after", "gdj",
    "gdj_on", "hit_reg", "dj_guard", "keeps_live", "lane_disjoint",
    "mark_rewritten", "guard_rewritten", "src_hold", "held_reader", "_owsb_hold",
    "_xu_reader", "_xu_rcovered", "_war_elided", "uniform_dests",
    "f64_convert_war", "_PEv", "_cfg_intern", "_join_order", "_touch", "_touch_unsb",
    "_waits", "_depbar",
    "war_floor")  # the packer builds its matrix from war_floor's two parts (war_labels, war_floor_of)
#: Module constants the Rust holds as literals; native runs only while they hold.
BAKED = {"_CFG_EMPTY": (0, ((),) * 7, ()), "_CFG_RET_LOST": -1,
         # Ctx::is_ovf: the two summary roots the packer passes
         "UNSB_OVERFLOW_ROOTS": frozenset(("<unsb-overflow>", "<unsb-overflow-held>")),
         # unsb_push: a read younger than this folds into the held summary
         "WAR_FLOOR_CROSS": 6}
#: What the packer reads from verify_barriers live on every call
#: (tests/test_cfgwalk_native.py checks it is exactly the packer's reads).
PACKED = (
    "ALL_PRED", "ARCH_ALIAS", "CFG_AGE_CAP", "CFG_CALL_DEPTH",
    "CFG_JOIN_AFTER", "CFG_MAX_VISITS", "COUNTED_INORDER_RTOKEN",
    "COUNTED_INORDER_WQ", "COUNTED_INORDER_WQ_ARCHES",
    "COUNTED_INORDER_WROOTS", "COUNTED_INORDER_W_ARCHES",
    "COUNTED_PTXAS_WROOTS", "F64_CONVERT_WAR", "LANE_RE",
    "OWSB_GMEM_W", "OWSB_XU_ROOTS", "SYNCS_ROOTS", "UNSB_CAP",
    "UNSB_OVERFLOW_HELD_ROOT", "UNSB_OVERFLOW_ROOT", "UNSB_READ_DISJOINT_KEEP", "WAR_SAMEPIPE_OK",
    "XU_RCOVER", "_XU_RCOVER", "_XU_RCOVER_BIT", "_cover_w_ok",
    "depbar_form", "_fixed_lat_roots", "_rq", "_waw_samepipe_ok", "_wq",
    "bar_sync_completes_sts", "call_target", "cfg_edge_bounds", "cfg_edge_charge",
    "convert_holds_source", "guard_may_skip",
    "guard_never_runs", "guard_of", "indexed_ldc", "may_skip", "opcode_tok",
    "_pred_writes", "rcls", "syncs_held_read", "syncs_phase_read", "uniform_reg",
    "ur_war_sources", "war_floor_of", "war_labels", "xu_ordered_forms", "xu_rcover_coverer",
    "xu_rcover_reader")
#: ``module.name`` reads by PORTED code that the port must follow; none today.
PACKED_ATTRS = ()

WHOLE_MODULES = ()
#: What _cfg_walk reads before either walk, and the native hook itself.
PRE_WALK = (
    "_cfg_build", "_split_blocks", "_block_of", "_landing_scopes",
    "CFG_FOLLOW_JUMP_TABLES", "Hazard", "_HIDDEN_DESC_BASES",
    "native_walk_mode", "_native_same", "_native_differs", "_cfg_noreturn_calls")
#: The walk's function-level imports, all pre-walk or the native hook's.
LOCAL_IMPORTS = (
    "import cfgwalk_native", "sass_sched.cfg.proven_landings",
    "sass_sched.cfg.unknown_transfers", "sass_sched.cfg.LANDINGS",
    "sass_sched.cfg.function_key")


class Refused(Exception):
    """The native walk cannot answer this call (the Python walk runs)."""


#: a PORTED object is verify_barriers' own: its file, its globals, no closure, no wrapper
_own = native_lib.Library._own


def ref_sha(objs=None, vb=None):
    """sha256 of the PORTED objects' native_lib.canon_source; None when unreadable, not
    verify_barriers' own, or not running the code its source compiles to (the file on disk
    changed under a process that imported the old one, as native_lib checks too)."""
    if vb is None:
        import verify_barriers as vb
    objs = objs if objs is not None else {n: getattr(vb, n) for n in PORTED}
    codes = native_lib._source_codes(vb)
    h = hashlib.sha256()
    for name in PORTED:
        if not _own(objs[name], vb) or not native_lib._code_is_source(objs[name], codes):
            return None
        try:
            src = native_lib.canon_source(objs[name])
        except (OSError, TypeError, SyntaxError):
            return None
        h.update(name.encode() + b"\0")
        h.update(src.encode())
    return h.hexdigest()


#: one slot: (module, {PORTED name: snapshot}), replaced whole so readers see one stamp
_STAMPED = [(None, {})]
_LOCK = threading.Lock()


def _fn_state(f):
    """A function's code and defaults, which can be swapped in place."""
    return (getattr(f, "__code__", None), getattr(f, "__defaults__", None),
            getattr(f, "__kwdefaults__", None))


def _snap(obj):
    """(object, class attributes, functions' code and defaults)."""
    if isinstance(obj, type):
        attrs = dict(vars(obj))
        fns = {k: _fn_state(v) for k, v in attrs.items() if callable(v)}
        return (obj, attrs, fns)
    return (obj, None, _fn_state(obj))


def live_ok(vb):
    """True while every PORTED attribute of ``vb`` is the stamped object with
    the same code and defaults, and every BAKED constant holds."""
    mod, stamped = _STAMPED[0]
    if mod is not vb or not stamped:
        return False
    for n, snap in stamped.items():
        o, attrs, fns = snap
        cur = getattr(vb, n, None)
        if cur is not o:
            return False
        if attrs is None:
            if _fn_state(cur) != fns:
                return False
            continue
        now = vars(cur)
        if now.keys() != attrs.keys() or any(now[k] is not v
                                             for k, v in attrs.items()):
            return False
        if any(_fn_state(now[k]) != st for k, st in fns.items()):
            return False
    return all(getattr(vb, n, None) == v for n, v in BAKED.items())


def lib_path():
    env = os.environ.get("VB_NATIVE_LIB")
    if env:
        return Path(env)
    name = "libcfgwalk.dylib" if sys.platform == "darwin" else "libcfgwalk.so"
    return CRATE / "target" / "release" / name


_LIB = {}
#: the crate (its own Cargo workspace)
CRATE = Path(__file__).resolve().parents[2] / "native" / "cfgwalk"


def library(vb=None):
    """(library, None) or (None, why not); the first refusal of each kind is told
    once in the log (native_lib.tell_python). Every answer is kept but a refusal
    made under a test's patch, which must not outlive the patch and is decided
    before any source is read: a stale library's check reads and hashes the
    ported sources, about 0.24 s, and would otherwise run on every walk."""
    if vb is None:
        import verify_barriers as vb
    p = lib_path()
    key = (str(p), id(vb))
    got = _LIB.get(key)
    if got is not None:
        return got
    with _LOCK:
        got = _LIB.get(key)
        if got is None:
            got = _load(p, vb)
            if got[0] is not None or not got[1].startswith("patched"):
                _LIB[key] = got
            if got[0] is None:
                native_lib.tell_python("libcfgwalk", got[1], "verify_barriers' cfg walk",
                                       "VB_NATIVE_WALK")
    return got


def _load(p, vb):
    if not all(_own(getattr(vb, n, None), vb) for n in PORTED):
        # cheap, before any source is read
        return (None, "patched: a ported helper is not verify_barriers' own")
    if not p.is_file():
        res = (None, "no native library at %s (make cfgwalk-native)" % p)
    else:
        try:
            lib = ctypes.CDLL(str(p))
            lib.cfgwalk_abi.restype = ctypes.c_uint32
            lib.cfgwalk_ref_sha.argtypes = [ctypes.c_char_p]
            lib.cfgwalk_run.restype = ctypes.c_int32
            lib.cfgwalk_run.argtypes = [
                ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
                ctypes.c_char_p, ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.cfgwalk_free.argtypes = [
                ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
            src_fn = getattr(lib, "cfgwalk_src_hash", None)
            if src_fn is None:
                # a library from before the source hash (ABI 3): the make target cures it
                stale = True
            else:
                src_fn.argtypes = [ctypes.c_char_p]
                src_buf = ctypes.create_string_buffer(65)
                src_fn(src_buf)
                built_hash = src_buf.value.decode("ascii", errors="replace")
                want_hash = native_lib.src_hash(CRATE)
                stale = want_hash is not None and built_hash != want_hash
            buf = ctypes.create_string_buffer(65)
            lib.cfgwalk_ref_sha(buf)
            sha = buf.value.decode()
            objs = {n: getattr(vb, n) for n in PORTED}
            want = ref_sha(objs, vb)
            if stale:
                res = (None, "native library built from another source tree "
                       "(another lib.rs) than %s (make cfgwalk-native)" % (CRATE / "src"))
            elif lib.cfgwalk_abi() != ABI:
                res = (None, "native library ABI %d, this module %d"
                       % (lib.cfgwalk_abi(), ABI))
            elif want is None:
                res = (None, "the Python walk's source is unreadable, or its file changed "
                       "since import (restart the process)")
            elif sha != want:
                res = (None, "native library ported from %s, the Python "
                       "walk is %s (port the change, then "
                       "cfgwalk_native.py --write)" % (sha[:12], want[:12]))
            else:
                _STAMPED[0] = (vb, {n: _snap(o) for n, o in objs.items()})
                res = (lib, None)
        except Exception as e:  # noqa: BLE001 -- any failure: Python runs
            res = (None, "native library failed to load: %s: %s"
                   % (type(e).__name__, e))
    return res


class _Tab:
    """An interning table: name -> id in first-seen order."""

    def __init__(self, first=()):
        self.ids = {}
        self.names = []
        for x in first:
            self.id(x)

    def id(self, x):
        k = self.ids.get(x)
        if k is None:
            k = self.ids[x] = len(self.names)
            self.names.append(x)
        return k


def _csr(rows):
    off, data = [0], []
    for r in rows:
        data.extend(r)
        off.append(len(data))
    return off, data


def _int(x):
    """``x`` if |x| < 2**40 (the Rust cannot overflow on it), else refuse."""
    if type(x) is not int or not -(1 << 40) < x < (1 << 40):
        raise Refused("bound: not a small int: %r" % (x,))
    return x


def pack(vb, texts, metas, stalls, wrtdb, readb, watdb, war_floors, info,
         vl_w, s4_unsb, floors_na, grps, strict, fp64_war, welide,
         cover_r_ok, dle, grcov, xo, arch, uexit, *, starts, ends, block_of,
         edges, entries, jt, unk, scopes, exits, hidden_ur, readers, writers,
         row_of, noret=frozenset()):
    """(int64 sections, names blob) for cfgwalk_run, read live from ``vb``."""
    n = len(texts)
    xu_rw = strict and vb._XU_RCOVER in cover_r_ok
    xu_bit = vb._XU_RCOVER_BIT in cover_r_ok
    xcanon = vb.ARCH_ALIAS.get(arch, arch)
    canon = xcanon
    ovf_name, ovfh_name = vb.UNSB_OVERFLOW_ROOT, vb.UNSB_OVERFLOW_HELD_ROOT

    # registers in name order (sorted names == sorted ids)
    regnames = set()
    for m in metas:
        regnames.update(m[0])
        regnames.update(m[1])
    regs = _Tab(sorted(regnames))
    guards = _Tab([""])
    rootst = _Tab()
    grpt = _Tab()
    queues = _Tab()
    optoks = _Tab()
    pred_order = sorted(vb.ALL_PRED)
    pred_bit = {p: k for k, p in enumerate(pred_order)}

    row = {k: [0] * n for k in ("root", "grp", "guard", "pw", "flags",
                                "optok", "lane_a", "lane_b", "db_sb",
                                "db_cnt", "callt", "scope")}
    reads_l, writes_l, rregs_l, xrd_l, dbbare_l = [], [], [], [], []
    for i in range(n):
        t = texts[i]
        reads, writes, _sig, root, _isbar = metas[i]
        g2 = vb.guard_of(t)
        flags = 0
        row["root"][i] = rootst.id(root)
        row["grp"][i] = grpt.id(grps[i])
        row["guard"][i] = guards.id(g2)
        pm = 0
        for p in vb._pred_writes(t, writes):
            pm |= 1 << pred_bit[p]
        row["pw"][i] = pm
        op = vb.opcode_tok(t)
        row["optok"][i] = optoks.id(op)
        reads_l.append([regs.id(x) for x in reads])
        writes_l.append([regs.id(x) for x in writes])
        rr = (tuple(x for x in reads if vb.rcls(x) == "R")
              + vb.ur_war_sources(root, t, reads))
        rregs_l.append([regs.id(x) for x in rr])
        if reads or writes:
            flags |= RF_HAS_RW
        phase = vb.syncs_phase_read(root, t, wrtdb[i])
        if vb.syncs_held_read(root, t, wrtdb[i]):
            flags |= RF_HELD_SYNCS   # held_reader's SYNCS half
        if (root in s4_unsb or (fp64_war and vb.f64_convert_war(root, t))
                or vb.indexed_ldc(root, t) or phase):
            flags |= RF_UNSB_RD
        if root in vl_w:
            flags |= RF_VL_W
        if op in grcov:
            flags |= RF_GRCOV
        if vb.xu_rcover_reader(xcanon, t):
            flags |= RF_XU_RC_READER
        if vb.xu_rcover_coverer(xcanon, t):
            flags |= RF_XU_RC_COVERER
        if vb.convert_holds_source(op.split(".")):
            flags |= RF_CONVERT_HOLDS
        if root == "EXIT":
            flags |= RF_EXIT
        lm = vb.LANE_RE.search(t)
        if lm:
            flags |= RF_LANE
            row["lane_a"][i] = _int(int(lm.group(1)))
            row["lane_b"][i] = _int(int(lm.group(2)))
        bare = []
        db = vb.depbar_form(t) if root == "DEPBAR" else None
        if db is not None and db.known and not db.guarded:
            # _depbar's reading: a .LE with an immediate count, or a bare set; a register
            # count retires nothing
            if db.sb is not None and db.count is not None:
                flags |= RF_DB_COUNTED
                row["db_sb"][i] = db.sb
                row["db_cnt"][i] = _int(db.count)
            elif db.sb is None:
                flags |= RF_DB_BARE
                bare = sorted(db.listed)
        dbbare_l.append(bare)
        if root in {"BAR", "LDS"} and not vb.guard_of(t):
            # the CTA-sync facts: a sync that completes the STS holds, one that only marks
            # them (_shared_store_sync: the deferred form, and a plain BAR.SYNC off its
            # measured arches or below its gap), and an unguarded LDS, which may
            # write a synced STS hold's registers (_touch, _touch_unsb)
            if op == "BAR.SYNC" and vb.bar_sync_completes_sts(canon, stalls[i]):
                flags |= RF_SYNC_IMM
            elif op in ("BAR.SYNC", "BAR.SYNC.DEFER_BLOCKING"):
                flags |= RF_SYNC_DEFER
            if root == "LDS":
                flags |= RF_SYNC_LDS
        if root == "RET":
            flags |= RF_RET
        if root == "CALL":
            flags |= RF_CALL
            if i in noret:
                flags |= RF_CALL_NORET
            ct = vb.call_target(t, row_of)
            row["callt"][i] = -1 if ct is None else ct
        else:
            row["callt"][i] = -1
        if root == "BREAK":
            flags |= RF_BREAK
        if root.startswith(("BRX", "JMX")):
            flags |= RF_BRXJMX
        for attr, bit in (("rows", RF_UNK_ROWS), ("rets", RF_UNK_RETS),
                          ("unproven", RF_UNK_UNPROVEN),
                          ("bsync", RF_UNK_BSYNC), ("calls", RF_UNK_CALLS),
                          ("abs_returns", RF_UNK_ABS_RETURNS)):
            if i in getattr(unk, attr):
                flags |= bit
        if i in jt:
            flags |= RF_JT
        xrd = vb.xu_ordered_forms(t, xo) if xo else ()
        xrd_l.append([optoks.id(x) for x in xrd])
        row["flags"][i] = flags
        row["scope"][i] = -1
    ovf, ovfh = rootst.id(ovf_name), rootst.id(ovfh_name)

    # scopes (unmet at a proven jump table)
    scope_rows, scope_reads, scope_exits = [], [], []
    for k, (rows_, reads_) in scopes.items():
        row["scope"][k] = len(scope_rows)
        scope_rows.append(sorted(rows_))
        scope_reads.append(sorted(regs.id(x) for x in reads_))
        scope_exits.append(1 if exits & rows_ else 0)

    # per register
    reg_flags, reg_rcls, reg_readers, writers_l = [], [], [], []
    for x in regs.names:
        f = 0
        if vb.uniform_reg(x):
            f |= 1
        if x.startswith("UR"):
            f |= 2
        if vb.uniform_reg(x) and x not in ("URZ", "UPT"):
            f |= 4
        reg_flags.append(f)
        reg_rcls.append(_RCLS.index(vb.rcls(x)))
        reg_readers.append(1 if readers[x] else 0)
        writers_l.append(sorted(writers.get(x, ())))

    # per guard; the negation is interned too, since gdj compares strings
    for g in list(guards.names):
        if g:
            guards.id("@!" + g[1:])
    guard_neg, guard_flags, guard_pred = [], [], []
    for g in guards.names:
        guard_neg.append(guards.ids.get("@!" + g[1:], -1) if g else -1)
        f = 0
        if g:
            f |= 1
        if vb.guard_never_runs(g):
            f |= 2
        if vb.guard_may_skip(g):
            f |= 4
        if g.lstrip("@!").startswith("UP"):
            f |= 8
        guard_flags.append(f)
        guard_pred.append(pred_bit.get(g.lstrip("@!"), -1) if g else -1)

    # per root
    fixed = vb._fixed_lat_roots(arch)
    root_flags = []
    for r in rootst.names:
        f = 0
        f |= 1 if r == "USETMAXREG" else 0
        f |= 2 if r == "STS" else 0
        f |= 4 if r == "DMMA" else 0
        f |= 8 if r in vb.OWSB_XU_ROOTS else 0
        f |= 16 if r in vb.OWSB_GMEM_W else 0
        f |= 32 if r in vb.SYNCS_ROOTS else 0
        f |= 64 if r in vb.F64_CONVERT_WAR else 0
        f |= 128 if r in fixed else 0
        f |= 256 if canon in vb.COUNTED_PTXAS_WROOTS.get(r, ()) else 0
        f |= 512 if (canon in vb.COUNTED_INORDER_W_ARCHES
                     and r in vb.COUNTED_INORDER_WROOTS) else 0
        f |= 1024 if r in vb.COUNTED_INORDER_RTOKEN else 0
        root_flags.append(f)

    # per group and queue
    grp_wq, grp_rq, grp_flags = [], [], []
    for gname in grpt.names:
        grp_wq.append(queues.id(vb._wq(gname)))
        grp_rq.append(queues.id(vb._rq(gname)))
        f = 0
        f |= 1 if gname == "xu" else 0
        f |= 2 if gname == "dmma" else 0
        f |= 4 if gname in floors_na else 0
        grp_flags.append(f)
    q_flags = []
    for q in queues.names:
        f = 0
        f |= 1 if vb._cover_w_ok(q) else 0
        f |= 2 if vb._waw_samepipe_ok(q) else 0
        f |= 4 if q in vb.WAR_SAMEPIPE_OK else 0
        f |= 8 if q in cover_r_ok else 0
        f |= 16 if (q in vb.COUNTED_INORDER_WQ or canon in
                    vb.COUNTED_INORDER_WQ_ARCHES.get(q, ())) else 0
        q_flags.append(f)

    # war floors for every (overwriter root, reader root) pair a walk can meet: war_floor is
    # war_floor_of over the two roots' war_labels, so each root's labels are taken once
    nr = len(rootst.names)
    wf = [NO_FLOOR] * (nr * nr)
    ow = {row["root"][i] for i in range(n) if metas[i][1]}
    rd_roots = {row["root"][i] for i in range(n)
                if readb[i] != 7 or row["flags"][i] & RF_UNSB_RD} | {ovf, ovfh}
    labels = {}

    def labels_of(x):
        got = labels.get(x)
        if got is None:
            got = labels[x] = vb.war_labels(rootst.names[x], arch)
        return got
    for a in ow:
        la = labels_of(a)
        for b in rd_roots:
            wf[a * nr + b] = _int(vb.war_floor_of(la, labels_of(b)))
    wel = []
    for (rr, orr), d in (welide or {}).items():
        if rr in rootst.ids and orr in rootst.ids:
            wel += [rootst.ids[rr], rootst.ids[orr], _int(d)]

    # the graph
    classes = _Tab(["call", "brft", "jt", "br", "ft"])
    edges_rows = []
    for es in edges:
        flat = []
        for v, cls in es:
            flat += [v, classes.id(cls)]
        edges_rows.append(flat)
    # the edge charge per block and class (CLASS_CHARGE, block-major), as the Python walk
    # asks verify_barriers.cfg_edge_charge per edge
    bounds = vb.cfg_edge_bounds(arch)
    charge = []
    try:
        for b in range(len(starts)):
            r = ends[b] - 1
            skips = vb.may_skip(texts[r])
            charge += [_int(vb.cfg_edge_charge(c, metas[r][3], stalls[r], skips, bounds))
                       for c in classes.names]
    except KeyError as e:
        raise Refused("no edge charge for %s" % e)

    names = bytearray()
    root_off = [0]
    for r in rootst.names:
        names += r.encode()
        root_off.append(len(names))
    reg_off = [len(names)]
    for x in regs.names:
        names += x.encode()
        reg_off.append(len(names))

    ent = vb.XU_RCOVER.get(xcanon)
    scal = [n, len(starts), int(bool(strict)), int(bool(fp64_war)),
            int(bool(xu_rw)), int(bool(xu_bit)), int(bool(dle)),
            int(bool(uexit)), int(bool(war_floors)), int(bool(info)),
            _int(vb.CFG_AGE_CAP), _int(vb.CFG_JOIN_AFTER),
            _int(vb.CFG_MAX_VISITS), _int(vb.CFG_CALL_DEPTH),
            _int(vb.UNSB_CAP), int(bool(vb.UNSB_READ_DISJOINT_KEEP)),
            int(ent is not None), int(ent is not None and ent[0] is None),
            int(bool(unk.closed)), int(bool(hidden_ur)), int(bool(exits)),
            len(regs.names), len(guards.names), nr, len(grpt.names),
            len(queues.names), ovf, guards.ids[""],
            classes.ids["call"], classes.ids["brft"], classes.ids["jt"],
            classes.ids["br"], classes.ids["ft"], len(classes.names), ovfh]
    stall = [_int(x) for x in stalls]
    jt_rows = [list(jt.get(i, ())) for i in range(n)]
    sec = {
        "SCALARS": scal,
        "ROW_ROOT": row["root"], "ROW_GRP": row["grp"],
        "ROW_WRTDB": [_int(x) for x in wrtdb],
        "ROW_READB": [_int(x) for x in readb],
        "ROW_WATDB": [_int(x) for x in watdb],
        "ROW_STALL": stall, "ROW_GUARD": row["guard"], "ROW_PW": row["pw"],
        "ROW_FLAGS": row["flags"], "ROW_OPTOK": row["optok"],
        "ROW_LANE_A": row["lane_a"], "ROW_LANE_B": row["lane_b"],
        "ROW_DB_SB": row["db_sb"], "ROW_DB_CNT": row["db_cnt"],
        "ROW_CALLT": row["callt"], "ROW_SCOPE": row["scope"],
        "SCOPE_EXITS": scope_exits, "REG_FLAGS": reg_flags,
        "REG_RCLS": reg_rcls, "REG_READERS": reg_readers,
        "GUARD_NEG": guard_neg, "GUARD_FLAGS": guard_flags,
        "GUARD_PRED": guard_pred, "ROOT_FLAGS": root_flags,
        "GRP_WQ": grp_wq, "GRP_RQ": grp_rq, "GRP_FLAGS": grp_flags,
        "Q_FLAGS": q_flags, "WAR_FLOOR": wf, "WELIDE": wel,
        "STARTS": list(starts), "ENDS": list(ends),
        "BLOCK_OF": list(block_of), "ENTRIES": list(entries),
        "CLASS_CHARGE": charge, "ROOT_NAME_OFF": root_off,
        "REG_NAME_OFF": reg_off,
    }
    for name, rows in (("READS", reads_l), ("WRITES", writes_l),
                       ("RREGS", rregs_l), ("XRD", xrd_l),
                       ("DBBARE", dbbare_l), ("JT", jt_rows),
                       ("SCOPE_ROWS", scope_rows),
                       ("SCOPE_READS", scope_reads), ("WRITERS", writers_l),
                       ("EDGES", edges_rows)):
        sec[name + "_OFF"], sec[name] = _csr(rows)
    head = [MAGIC, len(_SECTIONS)] + [0] * (2 * len(_SECTIONS))
    body = []
    pos = len(head)
    for k, name in enumerate(_SECTIONS):
        data = sec[name]
        head[2 + 2 * k] = pos + len(body)
        head[3 + 2 * k] = len(data)
        body.extend(data)
    return head + body, bytes(names)


def run(lib, ints, names, hazard):
    """The records of one packed walk, as ``hazard`` tuples."""
    import array
    arr = array.array("q", ints)
    buf, _n = arr.buffer_info()
    p_ints = ctypes.POINTER(ctypes.c_int64)()
    p_str = ctypes.POINTER(ctypes.c_uint8)()
    n_ints = ctypes.c_size_t()
    n_str = ctypes.c_size_t()
    code = lib.cfgwalk_run(
        ctypes.cast(buf, ctypes.POINTER(ctypes.c_int64)), len(arr),
        names, len(names), ctypes.byref(p_ints), ctypes.byref(n_ints),
        ctypes.byref(p_str), ctypes.byref(n_str))
    try:
        s = ctypes.string_at(p_str, n_str.value) if n_str.value else b""
        if code != 0:
            raise Refused("native walk refused (%d): %s"
                          % (code, s.decode(errors="replace")))
        v = p_ints[:n_ints.value]
    finally:
        lib.cfgwalk_free(p_ints, n_ints.value, p_str, n_str.value)
    out = []
    for k in range(0, len(v), 13):
        i, j, bar, sp, haz = v[k:k + 5]
        strs = [s[v[k + 5 + 2 * q]:v[k + 5 + 2 * q] + v[k + 6 + 2 * q]].decode()
                for q in range(4)]
        out.append(hazard(strs[0], strs[1], i, j, strs[2], bar, sp,
                          "HAZ" if haz else "INFO", strs[3]))
    return out


def report_mismatch(py, nat, inputs):
    """A shadow run's difference: stderr, and the inputs saved for a repro."""
    import pickle
    import tempfile
    d = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    h = hashlib.sha1(repr(inputs[0][:50]).encode()).hexdigest()[:12]
    p = d / ("cfgwalk_mismatch_%s.pkl" % h)
    try:
        with open(p, "wb") as f:
            pickle.dump(inputs, f)
    except OSError:
        p = None
    first = next((k for k, (a, b) in enumerate(zip(py, nat)) if a != b),
                 min(len(py), len(nat)))
    print("cfgwalk shadow: native differs from the Python walk at record "
          "%d (python %d records, native %d); inputs: %s"
          % (first, len(py), len(nat), p), file=sys.stderr)


#: answered calls and refusals by reason, this process
STATS = collections.Counter()
_TOLD = set()


def expected_refusal(why):
    """A refusal by design (a patched helper, an input past the native bound),
    as opposed to a missing or stale library, a packing failure or a panic."""
    return why.startswith("patched:") or "bound:" in why


def note(mode, why):
    """Count one outcome; shadow modes report refusals once per reason and
    shadow-strict fails an unexpected one."""
    if why is None:
        STATS["answered"] += 1
        return
    STATS["refused"] += 1
    STATS["refused: " + why[:80]] += 1
    if not mode.startswith("shadow"):
        return
    if why not in _TOLD:
        _TOLD.add(why)
        print("cfgwalk shadow: the native walk did not run: %s" % why,
              file=sys.stderr)
    if mode == "shadow-strict" and not expected_refusal(why):
        raise AssertionError("cfgwalk shadow-strict: the native walk should "
                             "have run: %s" % why)


def walk(vb, args, kw, hazard):
    """The native walk's records, or (None, why) when it does not answer."""
    lib, why = library(vb)
    if lib is None:
        return None, why
    if not live_ok(vb):
        return None, "patched: a ported helper or a baked constant changed"
    try:
        ints, names = pack(vb, *args, **kw)
        out = run(lib, ints, names, hazard)
    except Refused as e:
        return None, str(e)
    except Exception as e:  # noqa: BLE001 -- a fact the packer cannot encode
        return None, "native packing failed: %s: %s" % (type(e).__name__, e)
    if not live_ok(vb):
        # a patch that landed while it packed or walked
        return None, "patched: a ported helper or a baked constant changed mid-call"
    return out, None


def records_equal(a, b):
    """Every field of every record, in order, types included."""
    return [tuple((type(f), f) for f in h) for h in a] == \
        [tuple((type(f), f) for f in h) for h in b]


if __name__ == "__main__":
    # --stamp prints the sha the crate's REF_SHA must hold; --write writes it
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sha = ref_sha()
    if "--write" in sys.argv:
        p = CRATE / "REF_SHA"
        p.write_text(sha + "\n")
        print("wrote %s: %s" % (p, sha))
    else:
        print(sha)
