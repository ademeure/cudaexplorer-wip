"""Adapter routing `sass_sched` calls to the pure-Rust scheduler (`sched_rs_bridge`) unless `SASS_SCHED_RS=0`
(`SASS_SCHED_RS=1` is the default)."""

from __future__ import annotations

import collections
import os
import struct
import sys
from typing import Any, Optional, Sequence

from rsi_core import arches, ctrl, edit_suspension, sched_presets
from rsi_core.io import atomic_open

from .results import FillReport, Hazard, KernelSchedule, PartialFillResult
from .words import reference_free_inputs

_ENV_SWITCH = "SASS_SCHED_RS"
# Where a refusal on the Rust path sends a caller who needs what only Python serves; the one place to name a new
# load point for the Python scheduler.
PYTHON_ROUTE = ("build the Scheduler with python=True, or load it with sass_sched.load, which always returns "
                "Python's scheduler; or set SASS_SCHED_RS=0")
_INST_FLAG_COND_OP_ALWAYS_FALSE = 1 << 23


def _is_cond_op_always_false(d: dict[str, Any]) -> bool:
    """True when decoded instruction carries `InstFlags::COND_OP_ALWAYS_FALSE` (e.g. `BRA.U !UPT`)."""
    flags = d.get("flags", 0)
    if isinstance(flags, int):
        return bool(flags & _INST_FLAG_COND_OP_ALWAYS_FALSE)
    return "COND_OP_ALWAYS_FALSE" in str(flags)

_TIMING_KIND_MAP = {
    "FixedRaw": ("raw", "raw-loop"),
    "FixedWaw": ("waw", "waw-loop"),
    "FixedWar": ("war", "war-loop"),
    "EarlierLateReaderWar": ("war", "war-loop"),
    "IssueFloor": ("bar", "bar"),
    "FlowBreak": ("bar", "bar"),
    "ScoreboardFixedLawRaw": ("raw-law", "raw-law"),
    "ScoreboardFixedLawWaw": ("waw-law", "waw-law"),
    "TryAllocUndrained": ("alloc-drain", "alloc-drain"),
    "Sm120aLdgstsUnfilled": ("ldgsts-fill", "ldgsts-fill"),
}

_SB_KINDS = frozenset({
    "ScoreboardRaw",
    "ScoreboardWaw",
    "ScoreboardWar",
    "ScoreboardReuseBeforeDrain",
    "ExitLiveScoreboard",
})

# Matches sass-cfg/src/elf.rs `NON_CTRL_MASK_DEPBAR` bits [122..126) which encode DEPBAR fields, not reuse.
_DEPBAR_UPPER_MASK = ctrl.REUSE_MASK
_LO64_MASK = (1 << 64) - 1


def enabled() -> bool:
    """Return True when `SASS_SCHED_RS` is unset, blank or 1, False when 0, else raise RuntimeError."""
    raw = os.environ.get(_ENV_SWITCH)
    val = (raw or "").strip() or "1"
    if val == "0":
        return False
    if val == "1":
        return True
    raise RuntimeError(
        f"{_ENV_SWITCH}={val!r} is not a value it takes: unset it or set it to 1 for the pure-Rust scheduler "
        "(sass-isa/sched_rs), or set it to 0 for Python"
    )


def ensure_ready() -> None:
    """Verify the Rust shared library loads with matching ABI and build stamp (never falls back to Python)."""
    import sched_rs_bridge
    sched_rs_bridge.ensure_library()


def check_preset(mode: str) -> str:
    """Validate that `mode` maps to a preset supported by `sched_rs` and return `mode`."""
    import sched_rs_bridge
    sched_rs_bridge.check_preset(mode)
    return mode


def check_knobs(sched: Any = None) -> None:
    """Validate that no Python-only knob incompatible with `sched_rs` is active."""
    import sched_rs_bridge
    sched_rs_bridge.check_knobs(sched)


def fork_locks() -> tuple:
    """Return bridge fork locks when `sched_rs_bridge` is imported or the switch is on."""
    bridge = sys.modules.get("sched_rs_bridge")
    if bridge is None and enabled():
        import sched_rs_bridge as bridge
    if bridge is not None and hasattr(bridge, "fork_locks"):
        return tuple(bridge.fork_locks())
    return ()


def prewarm(
    arch: str,
    mode: str,
    *,
    want_yield: bool = True,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> None:
    """Warm the native Rust scheduler context and tables for `(arch, mode)`."""
    import sched_rs_bridge
    sched_rs_bridge.prewarm(
        arch,
        mode,
        want_yield=want_yield,
        data_dir=data_dir,
        bundle=bundle,
    )


def prewarm_decoder(arch: str) -> None:
    """Build the decode-only context, which fill_words reads its rows with and prewarm leaves out."""
    import sched_rs_bridge
    sched_rs_bridge.decode(arch, [])


def baked(
    arch: str,
    mode: str,
    *,
    want_yield: bool = True,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> bool:
    """Whether the fast-load cache holds the context `prewarm` builds for these arguments, as a new
    process's first load would take it. It builds nothing and makes no context, so it does not show
    that the library accepts the entry, and it raises where `prewarm` would before it builds."""
    import sched_rs_bridge
    return sched_rs_bridge.baked(arch, mode, want_yield=want_yield, data_dir=data_dir, bundle=bundle)


def _unpack_words(words: Sequence[int]) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    stalls, yields, wrtdb, readb, watdb = [], [], [], [], []
    for w in words:
        fields = ctrl.unpack(w)
        stalls.append(fields["stall"])
        yields.append(fields["yield"])
        wrtdb.append(fields["wbar"])
        readb.append(fields["rbar"])
        watdb.append(fields["wait"])
    return stalls, yields, wrtdb, readb, watdb


def check_contiguous_addrs(addrs: Optional[Sequence[int]], n: int, *, where: str = "SASS_SCHED_RS=1") -> None:
    """Verify ``addrs`` has length ``n`` and contiguous 16-byte PCs `[0, 16, ...]`."""
    if addrs is None:
        return
    if len(addrs) != n:
        raise ValueError(f"{where}: addrs length {len(addrs)} != row count {n}")
    if list(addrs) != [16 * i for i in range(n)]:
        raise RuntimeError(f"{where} requires contiguous 16-byte instruction addresses [0, 16, ...]")


def checked_words(words: Sequence[int], *, high: bool = False) -> list[int]:
    """Apply the bridge's word checks before composing or comparing two inputs."""
    import sched_rs_bridge
    return sched_rs_bridge.checked_words(words, high=high)


def validate_cubin_entry(elf_bytes: bytes, entry_name: str, compiled_words: Optional[Sequence[int]] = None) -> None:
    """Ensure ``entry_name`` resolves uniquely among `.text.*` sections of ``elf_bytes`` and matches ``compiled_words``."""
    _, kernels = _elf64_cubin_kernels(elf_bytes)
    matches = [k for k in kernels if k[0] == entry_name]
    if len(matches) != 1:
        raise ValueError(f"cubin entry {entry_name!r} resolved to {len(matches)} .text.{entry_name} section(s)")
    if compiled_words is not None:
        want = checked_words(compiled_words)
        have = matches[0][3]
        if len(have) != len(want) or have != want:
            raise ValueError(f"compiled_words do not match .text.{entry_name} in compiled_cubin")


def merge_his_onto_words(
    words: Sequence[int],
    his: Optional[Sequence[int]],
    *,
    texts: Optional[Sequence[str]],
    addrs: Optional[Sequence[int]] = None,
    reference_free: bool = False,
    where: str = "SASS_SCHED_RS=1",
) -> list[int]:
    """Validate lengths/addrs and merge caller ``his`` high 64 bits onto ``words`` low 64 bits."""
    w_vals = checked_words(words)
    n = len(w_vals)
    if texts is not None and len(texts) != n:
        raise ValueError(f"{where}: words length {n} != texts length {len(texts)}")
    check_contiguous_addrs(addrs, n, where=where)
    if his is None and not reference_free:
        return w_vals
    hi_vals = checked_words(his, high=True) if his is not None else [w >> 64 for w in w_vals]
    if len(hi_vals) != n:
        raise ValueError(f"{where}: his length {len(hi_vals)} != words length {n}")
    if reference_free:
        if texts is None:
            raise ValueError(f"{where}: reference_free requires texts to identify NOP fences and DEPBAR")
        _, hi_vals = reference_free_inputs(list(texts), hi_vals)
    return [(w & _LO64_MASK) | (h << 64) for w, h in zip(w_vals, hi_vals)]


def pack_verify_words(
    words: Sequence[int],
    *,
    texts: Optional[Sequence[str]] = None,
    his: Optional[Sequence[int]] = None,
    addrs: Optional[Sequence[int]] = None,
    stalls: Optional[Sequence[int]] = None,
    ylds: Optional[Sequence[int]] = None,
    wrtdb: Optional[Sequence[int]] = None,
    readb: Optional[Sequence[int]] = None,
    watdb: Optional[Sequence[int]] = None,
    reference_free: bool = False,
) -> list[int]:
    """Validate lengths/addrs, apply caller ``his`` (with optional ``reference_free``) and overlay controls."""
    base = merge_his_onto_words(
        words, his, texts=texts, addrs=addrs, reference_free=reference_free, where="Scheduler.verify"
    )
    n = len(base)
    for label, seq in (("stalls", stalls), ("ylds", ylds), ("wrtdb", wrtdb), ("readb", readb), ("watdb", watdb)):
        if seq is not None and len(seq) != n:
            raise ValueError(f"Scheduler.verify: {label} length {len(seq)} != row count {n}")
    if stalls is None and ylds is None and wrtdb is None and readb is None and watdb is None:
        return base
    out = []
    for i, w in enumerate(base):
        fields: dict[str, int] = {}
        if stalls is not None:
            fields["stall"] = stalls[i]
        if ylds is not None:
            fields["yield"] = ylds[i]
        if wrtdb is not None:
            fields["wbar"] = wrtdb[i]
        if readb is not None:
            fields["rbar"] = readb[i]
        if watdb is not None:
            fields["wait"] = watdb[i]
        out.append(ctrl.pack(fields, w))
    return out


_RowInfo = tuple[list[bool], list[bool], Optional[list[str]]]


def _decode_row_info(arch: str, words: Sequence[int]) -> _RowInfo:
    """Decode `(is_depbar, is_live_nop, decoded_texts)` directly from 128-bit words using `sched_rs`."""
    if not words:
        return [], [], []
    from . import loader
    import sched_rs_bridge
    try:
        decoded = sched_rs_bridge.decode(arch, words, check_legality=False)
    except (loader.Unavailable, FileNotFoundError, OSError):
        raise
    except RuntimeError as exc:
        msg = str(exc)
        if not msg.startswith("sass_rs_decode_words failed (rc -1):") or "null ctx" in msg or "panic" in msg.lower():
            raise
        n = len(words)
        return [False] * n, [False] * n, None
    is_depbar = [bool(d.get("mnemonic") == "DEPBAR") for d in decoded]
    is_live_nop = [
        bool(d.get("guard") != "Never" and (d.get("mnemonic") == "NOP" or _is_cond_op_always_false(d)))
        for d in decoded
    ]
    texts = [
        "NOP"
        if (d.get("guard") != "Never" and _is_cond_op_always_false(d))
        else ("@!PT " if d.get("guard") == "Never" else "") + str(d.get("full_sig") or d.get("mnemonic") or "NOP")
        for d in decoded
    ]
    return is_depbar, is_live_nop, texts


def _pin_rows(pins: dict[str, Any], n: int) -> list[dict[str, Any]]:
    """Give the request its own rows. Rust's InstPin defaults omitted fields to false."""
    supplied = list(pins.get("per_inst") or ())
    rows = [dict(supplied[i]) if i < len(supplied) else {} for i in range(n)]
    pins["per_inst"] = rows
    return rows


def _pin_fence_nops(words: list[int], is_live_nop: Sequence[bool], pins: dict[str, Any]) -> None:
    """Pin waiting fence NOPs on the request's copies, preserving any caller-pinned mask."""
    rows = None
    for i, word in enumerate(words):
        if not is_live_nop[i] or not ctrl.get(word, "wait"):
            continue
        if rows is None:
            rows = _pin_rows(pins, len(words))
        if not rows[i].get("wait_mask"):
            words[i] = ctrl.pack({"wait": 0x3F}, word)
        rows[i]["wait_mask"] = True


def _neutralize_words(
    words: Sequence[int],
    is_depbar: Optional[Sequence[bool]] = None,
    is_live_nop: Optional[Sequence[bool]] = None,
) -> list[int]:
    """Strip control bits (preserving DEPBAR `[122..126)` and live waiting NOP fences as `wait=0x3F`)."""
    base_fields = {
        "stall": 0,
        "yield": 0,
        "wbar": ctrl.BARRIER_NONE,
        "rbar": ctrl.BARRIER_NONE,
        "wait": 0,
        "reuse": 0,
    }
    out = []
    for i, w in enumerate(words):
        fields = dict(base_fields)
        if is_depbar and is_depbar[i]:
            fields["reuse"] = ctrl.get(w, "reuse")
        if is_live_nop and is_live_nop[i] and ctrl.get(w, "wait") != 0:
            fields["wait"] = 0x3F
        out.append(ctrl.pack(fields, w))
    return out


def _strip_barrier_words(
    words: Sequence[int],
    is_live_nop: Optional[Sequence[bool]] = None,
) -> list[int]:
    """Reset wbar=7, rbar=7, wait=0 (preserving live waiting NOP fences as `wait=0x3F`)."""
    out = []
    for i, w in enumerate(words):
        wait = 0x3F if (is_live_nop and is_live_nop[i] and ctrl.get(w, "wait") != 0) else 0
        out.append(ctrl.pack({"wbar": ctrl.BARRIER_NONE, "rbar": ctrl.BARRIER_NONE, "wait": wait}, w))
    return out


def _sb_rule_and_kind(rkind: str, prov: str, detail: str = "") -> tuple[str, str]:
    if prov.startswith("barrier.S2"):
        return "S2", "alloc-destless"
    if prov == "barrier.S3_alloc_uc_readb":
        return "S3", "alloc-uc-readb"
    if prov.startswith("barrier.S3"):
        return "S3", "alloc-fixedlat"
    if prov.startswith("barrier.S5"):
        return "S5", "missing-readb"
    if prov.startswith("barrier.S6"):
        if rkind != "ScoreboardReuseBeforeDrain" and detail.startswith("S6 ") and ":" in detail:
            tag = detail[3:detail.index(":")].strip()
            if tag:
                return "S6", tag
        return "S6", "reuse-before-drain"
    if prov.startswith("barrier.S7"):
        return "S7", "fast-wait"
    if prov == "barrier.X3.call-depth":
        return "X3", "call-depth"
    if prov == "barrier.X3.call":
        return "X3", "call-unresolved"
    if prov.startswith("barrier.X3"):
        return "X3", "transfer-unresolved"
    if prov.startswith("warpgroup.W1"):
        return "W1", "warpgroup-unwaited"
    if prov.startswith("tmem.T1"):
        return "T1", "tmem-unsynced"
    if prov == "scoreboard.D135_exit_uniform":
        return "S1", "exit-uniform"
    if prov in ("scoreboard.S1_unbarriered", "scoreboard.S2_unbarriered"):
        return "S1", ("waw-nosb" if rkind == "ScoreboardWaw" else "raw-nosb")
    if prov in ("scoreboard.S1", "scoreboard.S2"):
        return "S1", ("waw" if rkind == "ScoreboardWaw" else "raw")
    if prov == "scoreboard.S3_unbarriered":
        return "S4", "war-nosb"
    if prov == "scoreboard.S3":
        return "S4", "war"
    if rkind == "ScoreboardReuseBeforeDrain":
        return "S6", "reuse-before-drain"
    if rkind == "ScoreboardWaw":
        return "S1", "waw"
    if rkind == "ScoreboardWar":
        return "S4", "war"
    if rkind == "ExitLiveScoreboard":
        return "X3" if "X3" in prov else "S1", "exit-uniform" if "D135" in prov else "raw"
    return "S1", "raw"


def _sb_bar_from_cell(cell: str) -> int:
    if isinstance(cell, str) and cell.startswith("SB") and cell[2:].isdigit():
        val = int(cell[2:])
        if 0 <= val <= 5:
            return val
    return -1


def _sb_bar(cell: str, rkind: str, prov: str, detail: str, prod_pc: int, words: Optional[Sequence[int]]) -> int:
    sb = _sb_bar_from_cell(cell)
    if sb >= 0 or words is None or not (0 <= prod_pc < len(words)):
        return sb
    dlow = detail.lower()
    is_read = ("read" in dlow) or rkind == "ScoreboardWar" or prov.startswith("scoreboard.S3")
    val = ctrl.get(words[prod_pc], "rbar" if is_read else "wbar")
    return val if 0 <= val <= 5 else -1


def _is_scoreboard_hazard(rkind: str, prov: str) -> bool:
    return rkind in _SB_KINDS or prov.startswith(("barrier.", "scoreboard.", "warpgroup.", "tmem."))


def _raise_if_unattested_rw(raw_hazards: Sequence[dict[str, Any]], *, where: str, arch: str) -> None:
    import sass_rw
    unatt_sites = [
        (int(h.get("cons_pc", 0)), str(h.get("cons_sig", "?")), str(h.get("detail") or h.get("cons_sig", "?")))
        for h in raw_hazards
        if h.get("kind") == "UnknownPairRefused" and h.get("provenance") == "rw_unattested"
    ]
    if unatt_sites:
        raise sass_rw.GuessedRWError(unatt_sites, where=where, arch=arch)


def _own_accepted_records(
    raw_own: Sequence[dict[str, Any]],
    raw_routed: Sequence[bool] = (),
    raw_routes: Sequence[Sequence[Sequence[int]]] = (),
) -> list[Any]:
    if not raw_own:
        return []
    import contract_guard
    from . import surface as _surface
    out: list[Any] = []
    for idx, h in enumerate(raw_own):
        rkind = h.get("kind", "")
        pair = _TIMING_KIND_MAP.get(rkind)
        kind = (pair[1] if h.get("loop_carried") else pair[0]) if pair else rkind
        prod = None if h.get("prod_pc") is None else int(h["prod_pc"])
        cons = int(h.get("cons_pc", 0))
        addr = int(h.get("cons_addr", 0))
        prod_sig = str(h.get("prod_sig", ""))
        cons_sig = str(h.get("cons_sig", ""))
        reg = str(h.get("cell", ""))
        sp = int(h.get("observed", 0))
        fl = int(h.get("required", 0))
        hops = raw_routes[idx] if idx < len(raw_routes) else ()
        if hops:
            route: Any = None
            for hop in hops:
                route = (route, (int(hop[0]), int(hop[1])))
        elif bool(raw_routed[idx]) if idx < len(raw_routed) else False:
            route = contract_guard.RowsRoute(range(prod, cons)) if (prod is not None and prod < cons) else None
        else:
            route = None
        if prod is not None and route is not None:
            path: Optional[tuple[int, ...]] = tuple(contract_guard.route_rows(prod, route, cons))
        elif prod is not None and prod < cons:
            path = tuple(range(prod, cons))
        else:
            path = None
        hz = Hazard(
            kind=kind,
            addr=addr,
            producer=prod_sig,
            consumer=cons_sig,
            reg=reg,
            spacing=sp,
            floor=fl,
        )
        out.append(_surface.Spacing(
            family=_surface.VERIFY,
            kind=kind,
            producer=prod,
            consumer=cons,
            reg=reg,
            spacing=sp,
            floor=fl,
            path=path,
            unit=_surface.STALL,
            hazard=hz,
            raw=(kind, addr, prod_sig, cons_sig, reg, sp, fl, prod, route),
        ))
    return out


def _refusal_sb_hazard(h: dict[str, Any], rkind: str, prov: str, detail: str) -> Any:
    """Mirror fail-closed decode, CFG, convergence, and guessed-rw refusals into barrier_rules.Hazard."""
    import barrier_rules

    cons_pc = int(h.get("cons_pc", 0))
    cons_sig = str(h.get("cons_sig", ""))
    note = detail or prov
    if prov in ("decode", "decode.address_count", "arch.mismatch"):
        return barrier_rules.Hazard("DECODE", "decode", cons_pc, -1, cons_sig, -1, 0, "HAZ", note)
    if prov == "rw_unattested":
        return barrier_rules.Hazard(
            "S0",
            "guessed-rw",
            cons_pc,
            cons_pc,
            "",
            7,
            0,
            "HAZ",
            note,
        )
    if prov in ("cfg.fixpoint_cap", "cfg.bsync_pairing_cap") or rkind == "VerificationUnconverged":
        return barrier_rules.Hazard("X3", "cfg-truncated", cons_pc, -1, "", -1, 0, "HAZ", note)
    if prov in ("cfg.unauthenticated_ret", "cfg.unresolved_branch", "cfg.opaque_indirect", "cfg.elf_auth") or rkind == "OpaqueIndirectBranch":
        return barrier_rules.Hazard("X3", "transfer-unresolved", cons_pc, -1, "", -1, 0, "HAZ", note)
    if prov.startswith("cfg."):
        kind = prov.removeprefix("cfg.").replace("_", "-") or "transfer-unresolved"
        return barrier_rules.Hazard("X3", kind, cons_pc, -1, "", -1, 0, "HAZ", note)
    if rkind == "ControlLegality":
        return barrier_rules.Hazard("LEGAL", prov or "control-legality", cons_pc, -1, cons_sig, -1, 0, "HAZ", note)
    return None


def _sb_row_pair(rule: str, hkind: str, cons_pc: int, prod_pc: int) -> tuple[int, int]:
    """Match Python barrier_scan's (producer, consumer) row order for two-row S6 token hazards."""
    if rule == "S6" and prod_pc >= 0 and hkind in (
        "token-past-bar",
        "token-not-waited",
        "token-unresolved",
        "missing-wrtdb",
    ):
        return prod_pc, cons_pc
    return cons_pc, prod_pc


def _classify_hazards(
    raw_hazards: Sequence[dict[str, Any]],
    *,
    words: Optional[Sequence[int]] = None,
) -> tuple[list[Hazard], list[Any]]:
    import barrier_rules
    timing: list[Hazard] = []
    sb: list[Any] = []
    for h in raw_hazards:
        rkind = h.get("kind", "")
        prov = h.get("provenance", "")
        detail = str(h.get("detail") or "")
        if _is_scoreboard_hazard(rkind, prov):
            rule, hkind = _sb_rule_and_kind(rkind, prov, detail)
            cell = h.get("cell", "")
            cons_pc = int(h.get("cons_pc", 0))
            prod_pc = -1 if h.get("prod_pc") is None else int(h["prod_pc"])
            row_i, row_j = _sb_row_pair(rule, hkind, cons_pc, prod_pc)
            sb.append(barrier_rules.Hazard(
                rule=rule,
                kind=hkind,
                i=row_i,
                j=row_j,
                reg=cell,
                bar=_sb_bar(cell, rkind, prov, detail, prod_pc, words),
                spacing=h.get("observed"),
                sev="HAZ",
                note=detail or prov,
            ))
        else:
            pair = _TIMING_KIND_MAP.get(rkind)
            kind = (pair[1] if h.get("loop_carried") else pair[0]) if pair else rkind
            timing.append(Hazard(
                kind=kind,
                addr=int(h.get("cons_addr", 0)),
                producer=h.get("prod_sig", ""),
                consumer=h.get("cons_sig", ""),
                reg=h.get("cell", ""),
                spacing=int(h.get("observed", 0)),
                floor=int(h.get("required", 0)),
            ))
            # Never report a clean barrier walk when decoding, CFG authentication, legality, or convergence refused.
            mirrored = _refusal_sb_hazard(h, rkind, prov, detail)
            if mirrored is not None and mirrored.sev == "HAZ":
                sb.append(mirrored)
    return timing, sb


def _make_infeasibilities(raw_infs: Sequence[dict[str, Any]]) -> list[Any]:
    import sched_constraints
    out = []
    for inf in raw_infs:
        out.append(sched_constraints.Infeasibility(
            rule=str(inf.get("reason", "rust-refused")).lower(),
            i=int(inf.get("prod_pc")) if inf.get("prod_pc") is not None else int(inf.get("cons_pc", 0)),
            j=int(inf.get("cons_pc", 0)),
            floor=inf.get("required"),
            achieved=inf.get("observed"),
            note=str(inf.get("reason", "PathCapacitySaturated")),
        ))
    return out


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def resolve_origin(
    n: int,
    origin: Optional[Sequence[Optional[int]]],
    reference: Optional[tuple],
    *,
    ref_len: Optional[int] = None,
) -> Optional[list[Optional[int]]]:
    """Resolve an explicit `origin` list or extract a validated origin map from `reference`. An explicit
    `origin` beside a `reference` stands only where the reference's own map says the same (Python has no
    `origin` argument, so the reference decides), else nothing is vouched."""
    if origin is not None:
        if reference is None:
            return list(origin)
        from_ref = resolve_origin(n, None, reference, ref_len=ref_len)
        same = list(range(n)) if from_ref is None else from_ref
        return list(origin) if list(origin) == same else [None] * n
    if reference is None:
        return None
    if not isinstance(reference, (list, tuple)):
        return [None] * n
    ref_texts = reference[0] if len(reference) > 0 else None
    ref_addrs = reference[2] if len(reference) > 2 else None
    rmap = reference[3] if len(reference) > 3 else None

    def whole_program() -> Optional[list[Optional[int]]]:
        # Python's vouch.own_rows without a "rows" map: only the whole program at the same pcs, the identity
        if isinstance(ref_texts, (list, tuple)) and (
            len(ref_texts) != n or (ref_len is not None and len(ref_texts) != ref_len)
        ):
            return [None] * n
        if ref_addrs is not None:
            if (
                not isinstance(ref_addrs, (list, tuple))
                or len(ref_addrs) != n
                or (ref_len is not None and len(ref_addrs) != ref_len)
                or not all(_is_non_bool_int(a) for a in ref_addrs)
                or list(ref_addrs) != [16 * i for i in range(len(ref_addrs))]
            ):
                return [None] * n
        return None

    if rmap is None:
        return whole_program()

    if not isinstance(rmap, dict):
        return [None] * n
    if "origin" in rmap and "rows" not in rmap:
        # Python reads no "origin" without "rows" (vouch.own_rows), so neither may Rust: an origin list
        # alone would let filtered reference rows pass as the identity
        return whole_program()

    if "original" in rmap and rmap["original"] is not None:
        orig_prog = rmap["original"]
        if not isinstance(orig_prog, (list, tuple)) or (ref_len is not None and len(orig_prog) != ref_len):
            return [None] * n

    if "origin" in rmap:
        orig = rmap["origin"]
        if not isinstance(orig, (list, tuple)) or len(orig) != n:
            return [None] * n
        out: list[Optional[int]] = []
        for q in orig:
            if q is None:
                out.append(None)
            elif not _is_non_bool_int(q) or q < 0 or (ref_len is not None and q >= ref_len):
                return [None] * n
            else:
                out.append(int(q))
        if "rows" in rmap:
            rows = rmap["rows"]
            if not isinstance(rows, (list, tuple)):
                return [None] * n
            # every row a map claims is checked against its reference address, so a map without them vouches nothing
            if not isinstance(ref_addrs, (list, tuple)) or len(ref_addrs) != len(rows):
                return [None] * n
            held_cand: set[int] = set()
            for q, k in enumerate(rows):
                if k is None:
                    continue
                if not _is_non_bool_int(k) or not (0 <= k < n) or k in held_cand:
                    return [None] * n
                if ref_addrs is not None:
                    a = ref_addrs[q]
                    if not _is_non_bool_int(a) or a < 0 or a % 16 != 0 or out[k] != a // 16:
                        return [None] * n
                held_cand.add(k)
            if "edited" in rmap and rmap["edited"] is not None:
                edited = rmap["edited"]
                if not isinstance(edited, (list, tuple)) or len(edited) != len(rows):
                    return [None] * n
                for q, ek in enumerate(edited):
                    if not _is_non_bool_int(ek) or not (0 <= ek < n):
                        return [None] * n
                    if rows[q] is not None and rows[q] != ek:
                        return [None] * n
                    if ref_addrs is not None:
                        a = ref_addrs[q]
                        if not _is_non_bool_int(a) or a < 0 or a % 16 != 0 or out[ek] != a // 16:
                            return [None] * n
            out = [out[k] if k in held_cand else None for k in range(n)]
        return out

    if "rows" in rmap:
        rows = rmap["rows"]
        if not isinstance(rows, (list, tuple)):
            return [None] * n
        if ref_addrs is not None:
            if not isinstance(ref_addrs, (list, tuple)) or len(ref_addrs) != len(rows):
                return [None] * n
            if not all(_is_non_bool_int(a) and a >= 0 and a % 16 == 0 for a in ref_addrs):
                return [None] * n
            orig_idxs = [int(a) // 16 for a in ref_addrs]
            if len(set(orig_idxs)) != len(orig_idxs):
                return [None] * n
            if ref_len is not None and any(oi >= ref_len for oi in orig_idxs):
                return [None] * n
        else:
            if ref_len is not None and len(rows) != ref_len:
                return [None] * n
            orig_idxs = list(range(len(rows)))
        out_r: list[Optional[int]] = [None] * n
        for q, k in enumerate(rows):
            if k is None:
                continue
            if not _is_non_bool_int(k) or not (0 <= k < n) or out_r[k] is not None:
                return [None] * n
            out_r[k] = orig_idxs[q]
        return out_r

    return [None] * n


def _schedule_words_raw(
    arch: str,
    mode: str,
    words: Sequence[int],
    *,
    elf: Optional[bytes] = None,
    reference: Optional[Sequence[int]] = None,
    origin: Optional[Sequence[Optional[int]]] = None,
    pins: Optional[dict[str, Any]] = None,
    reference_free: bool = False,
    edit_refusal: Optional[str] = None,
    texts: Optional[Sequence[str]] = None,
    want_yield: bool = True,
    want_barriers: bool = False,
    compiled_own: Optional[bool] = None,
    vouch_tryalloc: Optional[bool] = None,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
    pipe_extrapolation: Optional[bool] = None,
    row_info: Optional[_RowInfo] = None,
) -> tuple[KernelSchedule, Optional[list[int]]]:
    """Schedule 128-bit ``words`` via `sched_rs` and return ``(KernelSchedule, accepted_words_or_None)``."""
    if reference_free:
        want_yield = True
        want_barriers = True
    if not want_yield:
        raise RuntimeError("SASS_SCHED_RS=1 requires want_yield=True (sched_rs schedules stalls and yields jointly)")
    import sched_rs_bridge
    in_words = checked_words(words)
    n = len(in_words)
    eff_pins = dict(pins or {})
    eff_own = compiled_own
    if reference_free:
        is_depbar, is_live_nop, dec_texts = row_info or _decode_row_info(arch, in_words)
        in_words = _neutralize_words(in_words, is_depbar, is_live_nop)
        reference = None
        origin = None
        eff_own = False
        if texts is None:
            texts = dec_texts
        _pin_fence_nops(in_words, is_live_nop, eff_pins)
        eff_pins.setdefault("preserve_wait_keep", True)
    elif want_barriers:
        # Native scheduling decodes every instruction. Only waiting NOPs need a Python pin.
        if row_info is not None or any(ctrl.get(w, "wait") for w in in_words):
            _, is_live_nop, _ = row_info or _decode_row_info(arch, in_words)
            _pin_fence_nops(in_words, is_live_nop, eff_pins)
        eff_pins.setdefault("keep_unexplained_waits", True)
    else:
        # Keeping every barrier also pins every fence, with its original wait mask.
        for row in _pin_rows(eff_pins, n):
            row.update(write_bar=True, read_bar=True, wait_mask=True)
        eff_pins["allow_pinned_wait_add"] = False
        eff_pins.setdefault("preserve_wait_keep", True)
    res = sched_rs_bridge.schedule(
        arch,
        in_words,
        mode,
        pins=eff_pins,
        elf=elf,
        reference=reference,
        origin=origin,
        compiled_own=eff_own,
        vouch_tryalloc=vouch_tryalloc,
        data_dir=data_dir,
        bundle=bundle,
        pipe_extrapolation=pipe_extrapolation,
    )
    accepted_words = res.get("words")
    out_words = accepted_words if accepted_words is not None else in_words
    stalls, yields, wrtdb, readb, watdb = _unpack_words(out_words)
    raw_hazards = res.get("hazards") or ()
    _raise_if_unattested_rw(raw_hazards, where="sched_rs.schedule", arch=arch)
    guessed_rw = list(res.get("guessed_rw") or ())
    hazards, sb_hazards = _classify_hazards(raw_hazards, words=out_words)
    infs = _make_infeasibilities(res.get("infeasibilities") or ())
    internal = not_scheduling(raw_hazards, res.get("infeasibilities") or ())
    # The bridge drops the words of an "Accepted" report whose row count changed (a NOP carrier), so a
    # schedule without accepted words is a refusal too, never a clean one built from the input words.
    if (res.get("status") != "Accepted" or accepted_words is None) and not hazards and not sb_hazards and not infs:
        internal += (NO_REASON,)
        import sched_constraints
        infs.append(sched_constraints.Infeasibility(
            rule="rust-refused",
            i=0,
            j=0,
            note=f"sched_rs returned status {res.get('status')!r}"
                 + ("" if accepted_words is not None else " with no accepted words"),
        ))
    clear_reuse_flags = tuple(
        bool(ctrl.get(in_words[i], "reuse") != 0 and ctrl.get(out_words[i], "reuse") == 0)
        for i in range(n)
    )
    reuse_masks = tuple(
        ctrl.get(out_words[i], "reuse")
        if ctrl.get(out_words[i], "reuse") != ctrl.get(in_words[i], "reuse")
        else None
        for i in range(n)
    )
    ks = KernelSchedule(
        stalls=stalls,
        yields=yields,
        reuse_conflicts=0,
        hazards=hazards,
        wrtdb=wrtdb,
        readb=readb,
        watdb=watdb,
        barrier_hazards=sb_hazards,
        barrier_cflow="cfg",
        infeasibilities=infs,
        reference_free=reference_free,
        texts=list(texts) if texts is not None else None,
        edit_refusal=edit_refusal,
        guessed_rw=guessed_rw,
        variant=mode,
        clear_reuse_rows=clear_reuse_flags if any(clear_reuse_flags) else None,
        reuse_masks=reuse_masks if any(m is not None for m in reuse_masks) else None,
        not_scheduling=internal,
        own_accepted=_own_accepted_records(
            res.get("own_accepted") or (),
            res.get("own_accepted_routed") or (),
            res.get("own_accepted_routes") or (),
        ),
    )
    return ks, (list(accepted_words) if accepted_words is not None else None)


def schedule_words(
    arch: str,
    mode: str,
    words: Sequence[int],
    *,
    elf: Optional[bytes] = None,
    reference: Optional[Sequence[int]] = None,
    origin: Optional[Sequence[Optional[int]]] = None,
    pins: Optional[dict[str, Any]] = None,
    reference_free: bool = False,
    edit_refusal: Optional[str] = None,
    texts: Optional[Sequence[str]] = None,
    want_yield: bool = True,
    want_barriers: bool = False,
    compiled_own: Optional[bool] = None,
    vouch_tryalloc: Optional[bool] = None,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
    pipe_extrapolation: Optional[bool] = None,
) -> KernelSchedule:
    """Schedule 128-bit instruction ``words`` using `sched_rs` and return a `KernelSchedule`."""
    return _schedule_words_raw(
        arch,
        mode,
        words,
        elf=elf,
        reference=reference,
        origin=origin,
        pins=pins,
        reference_free=reference_free,
        edit_refusal=edit_refusal,
        texts=texts,
        want_yield=want_yield,
        want_barriers=want_barriers,
        compiled_own=compiled_own,
        vouch_tryalloc=vouch_tryalloc,
        data_dir=data_dir,
        bundle=bundle,
        pipe_extrapolation=pipe_extrapolation,
    )[0]


def verify_words(
    arch: str,
    mode: str,
    words: Sequence[int],
    *,
    elf: Optional[bytes] = None,
    reference: Optional[Sequence[int]] = None,
    origin: Optional[Sequence[Optional[int]]] = None,
    pins: Optional[dict[str, Any]] = None,
    compiled_own: Optional[bool] = None,
    vouch_tryalloc: Optional[bool] = None,
    own_accepted: Optional[list] = None,
    calls: Optional[dict[int, set[tuple[int, int]]]] = None,
    raise_on_guessed_rw: bool = True,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
    pipe_extrapolation: Optional[bool] = None,
    internal: Optional[list] = None,
) -> tuple[list[Hazard], list[Any]]:
    """Verify 128-bit ``words`` under ``mode`` and return ``(timing_hazards, barrier_hazards)``. ``internal``, when
    given, collects the names of the records that are no scheduling refusal (``not_scheduling``)."""
    import sched_rs_bridge
    rep = sched_rs_bridge.verify(
        arch,
        words,
        mode,
        elf=elf,
        reference=reference,
        origin=origin,
        pins=pins,
        compiled_own=compiled_own,
        vouch_tryalloc=vouch_tryalloc,
        data_dir=data_dir,
        bundle=bundle,
        pipe_extrapolation=pipe_extrapolation,
    )
    raw_hazards = rep.get("hazards") or ()
    if raise_on_guessed_rw:
        _raise_if_unattested_rw(raw_hazards, where="sched_rs.verify", arch=arch)
    timing, sb = _classify_hazards(raw_hazards, words=words)
    if internal is not None:
        internal.extend(not_scheduling(raw_hazards, ()))
    if own_accepted is not None:
        own_accepted.extend(_own_accepted_records(
            rep.get("own_accepted") or (),
            rep.get("own_accepted_routed") or (),
            rep.get("own_accepted_routes") or (),
        ))
    if calls is not None:
        for bh in sb:
            if bh.rule == "X3" and bh.kind == "call-unresolved":
                calls.setdefault(bh.i, set()).add((bh.j, bh.bar))
    return timing, sb


def _validate_pin_masks(n: int, stall_pin: Any, bar_pin: Any, stall_raise: Any) -> tuple[list[bool], list[bool], list[bool]]:
    import sched_constraints
    c_main = sched_constraints.Constraints.from_masks(n, stall_pin, bar_pin)
    c_raise = sched_constraints.Constraints.from_masks(n, stall_raise, None)
    s_mask = list(c_main.stall_fixed) if c_main.stall_fixed is not None else [False] * n
    b_mask = list(c_main.set_fixed) if c_main.set_fixed is not None else [False] * n
    r_mask = list(c_raise.stall_fixed) if c_raise.stall_fixed is not None else [False] * n
    return s_mask, b_mask, r_mask


def fill_partial_words(
    arch: str,
    mode: str,
    words: Sequence[int],
    *,
    elf: Optional[bytes] = None,
    stall_pin: Any = None,
    bar_pin: Any = None,
    stall_raise: Any = None,
    reference: Optional[Sequence[int]] = None,
    origin: Optional[Sequence[Optional[int]]] = None,
    vouch_tryalloc: Optional[bool] = None,
    edit_refusal: Optional[str] = None,
    texts: Optional[Sequence[str]] = None,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
    pipe_extrapolation: Optional[bool] = None,
) -> PartialFillResult:
    """Constrained partial fill via `sched_rs` over 128-bit ``words``."""
    import sched_rs_bridge
    in_words = checked_words(words)
    n = len(in_words)
    s_mask, b_mask, r_mask = _validate_pin_masks(n, stall_pin, bar_pin, stall_raise)
    eff_raise = [bool(s_mask[i] and r_mask[i]) for i in range(n)]
    per_inst = [
        {
            "stall": s_mask[i],
            "yield_bit": s_mask[i],
            "write_bar": b_mask[i],
            "read_bar": b_mask[i],
            "wait_mask": b_mask[i],
            "reuse_mask": False,
            "allow_stall_raise": eff_raise[i],
        }
        for i in range(n)
    ]
    pins: dict[str, Any] = {
        "per_inst": per_inst,
        "preserve_wait_keep": True,
        "allow_pinned_wait_add": True,
        "keep_unexplained_waits": True,
    }
    res = sched_rs_bridge.schedule(
        arch,
        in_words,
        mode,
        pins=pins,
        elf=elf,
        reference=reference,
        origin=origin,
        compiled_own=False,
        vouch_tryalloc=vouch_tryalloc,
        data_dir=data_dir,
        bundle=bundle,
        pipe_extrapolation=pipe_extrapolation,
    )
    accepted_words = res.get("words")
    out_words = accepted_words if accepted_words is not None else in_words
    stalls, yields, wrtdb, readb, watdb = _unpack_words(out_words)
    raw_hazards = res.get("hazards") or ()
    _raise_if_unattested_rw(raw_hazards, where="sched_rs.fill_partial", arch=arch)
    guessed_rw = list(res.get("guessed_rw") or ())
    hazards, sb_hazards = _classify_hazards(raw_hazards, words=out_words)
    infs = _make_infeasibilities(res.get("infeasibilities") or ())
    if res.get("status") != "Accepted":
        import barrier_rules
        import sched_constraints
        for raw_h in raw_hazards:
            rkind = raw_h.get("kind", "")
            prov = raw_h.get("provenance", "")
            detail = str(raw_h.get("detail") or "")
            cons_pc = int(raw_h.get("cons_pc", 0))
            prod_pc = int(raw_h["prod_pc"]) if raw_h.get("prod_pc") is not None else cons_pc
            if _is_scoreboard_hazard(rkind, prov):
                wrule, wkind = _sb_rule_and_kind(rkind, prov, detail)
                raw_prod = -1 if raw_h.get("prod_pc") is None else int(raw_h["prod_pc"])
                row_i, row_j = _sb_row_pair(wrule, wkind, cons_pc, raw_prod)
                infs.append(sched_constraints.scoreboard_record(barrier_rules.Hazard(
                    rule=wrule,
                    kind=wkind,
                    i=row_i,
                    j=row_j,
                    reg=raw_h.get("cell", ""),
                    bar=_sb_bar(raw_h.get("cell", ""), rkind, prov, detail, raw_prod, out_words),
                    spacing=0,
                    sev="HAZ",
                    note=detail or prov,
                )))
            else:
                pair = _TIMING_KIND_MAP.get(rkind)
                kind = (pair[1] if raw_h.get("loop_carried") else pair[0]) if pair else rkind
                infs.append(sched_constraints.Infeasibility(
                    rule=kind,
                    i=prod_pc,
                    j=cons_pc,
                    floor=raw_h.get("required"),
                    achieved=raw_h.get("observed"),
                    reg=raw_h.get("cell", ""),
                    note=f"{raw_h.get('prod_sig', '')} -> {raw_h.get('cons_sig', '')}",
                ))
        if not infs:
            infs.append(sched_constraints.Infeasibility(
                rule="rust-refused", i=0, j=0, note=f"sched_rs status={res.get('status')!r}",
            ))

    in_stalls = [ctrl.get(w, "stall") for w in in_words]
    in_yields = [ctrl.get(w, "yield") for w in in_words]
    in_wrtdb = [ctrl.get(w, "wbar") for w in in_words]
    in_readb = [ctrl.get(w, "rbar") for w in in_words]
    in_watdb = [ctrl.get(w, "wait") for w in in_words]
    pin_violations: list[str] = []
    for i in range(n):
        if s_mask[i]:
            if eff_raise[i]:
                if stalls[i] < in_stalls[i] or (stalls[i] == in_stalls[i] and yields[i] != in_yields[i]):
                    pin_violations.append(
                        f"inst {i}: raise-pinned (stall={in_stalls[i]}, yield={in_yields[i]}) "
                        f"moved to (stall={stalls[i]}, yield={yields[i]})"
                    )
            elif stalls[i] != in_stalls[i] or yields[i] != in_yields[i]:
                pin_violations.append(
                    f"inst {i}: pinned control (stall={in_stalls[i]}, yield={in_yields[i]}) "
                    f"changed to (stall={stalls[i]}, yield={yields[i]})"
                )
        if b_mask[i]:
            if wrtdb[i] != in_wrtdb[i]:
                pin_violations.append(f"O2 wrtdb[{i}]={wrtdb[i]} != pinned {in_wrtdb[i]}")
            if readb[i] != in_readb[i]:
                pin_violations.append(f"O2 readb[{i}]={readb[i]} != pinned {in_readb[i]}")
        if (watdb[i] & in_watdb[i]) != in_watdb[i]:
            pin_violations.append(f"O3 watdb[{i}]=0x{watdb[i]:02x} drops input wait 0x{in_watdb[i]:02x}")
    raised = [
        (i, in_stalls[i], stalls[i])
        for i in range(n)
        if eff_raise[i] and stalls[i] > in_stalls[i]
    ]
    clear_reuse_flags = tuple(
        bool(ctrl.get(in_words[i], "reuse") != 0 and ctrl.get(out_words[i], "reuse") == 0)
        for i in range(n)
    )
    reuse_masks = tuple(
        ctrl.get(out_words[i], "reuse")
        if ctrl.get(out_words[i], "reuse") != ctrl.get(in_words[i], "reuse")
        else None
        for i in range(n)
    )
    ok = (
        res.get("status") == "Accepted"
        and accepted_words is not None
        and not hazards
        and not sb_hazards
        and not pin_violations
    )
    return PartialFillResult(
        stalls=stalls,
        yields=yields,
        wrtdb=wrtdb,
        readb=readb,
        watdb=watdb,
        ok=ok,
        infeasibilities=infs,
        pin_violations=pin_violations,
        texts=list(texts) if texts is not None else None,
        floor_layer="none" if mode == "exact" else mode,
        guessed_rw=guessed_rw,
        raised=raised,
        edit_refusal=edit_refusal,
        clear_reuse_rows=clear_reuse_flags if any(clear_reuse_flags) else None,
        reuse_masks=reuse_masks if any(m is not None for m in reuse_masks) else None,
    )


def _elf64_cubin_kernels(data: bytes) -> tuple[str, list[tuple[str, int, int, list[int]]]]:
    """Extract ``(canonical_arch, [(kernel_name, text_off, text_size, words)])`` directly from ELF64 bytes."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian ELF64 image")
    sm = edit_suspension.cubin_sm(data)
    if sm is None:
        raise ValueError("cubin ELF header carries no SM architecture in e_flags")
    arch = arches.canonical_arch(f"sm_{sm}", alias=True)
    if arch is None:
        raise ValueError(f"unsupported SM architecture sm_{sm} in cubin ELF header")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    if shentsize < 64:
        raise ValueError("invalid ELF64 section header entry size")
    if shnum == 0 and shoff + shentsize <= len(data):
        shnum, = struct.unpack_from("<Q", data, shoff + 32)
    if shnum == 0 or shoff + shnum * shentsize > len(data):
        raise ValueError("ELF64 section table does not fit image")
    if shstrndx == 0xFFFF:
        shstrndx, = struct.unpack_from("<I", data, shoff + 40)
    if shstrndx >= shnum:
        raise ValueError("ELF64 string table index out of range")
    stroff, strsize = struct.unpack_from("<QQ", data, shoff + shstrndx * shentsize + 24)
    if stroff + strsize > len(data):
        raise ValueError("ELF64 section string table out of bounds")
    shstr = data[stroff:stroff + strsize]
    kernels: list[tuple[str, int, int, list[int]]] = []
    seen_names: set[str] = set()
    for i in range(shnum):
        base = shoff + i * shentsize
        name_off, sh_type = struct.unpack_from("<II", data, base)
        sec_off, sec_size = struct.unpack_from("<QQ", data, base + 24)
        if name_off >= len(shstr):
            raise ValueError("ELF64 section name offset out of range")
        end = shstr.find(b"\0", name_off)
        if end < 0:
            raise ValueError("unterminated section name in ELF64 string table")
        sec_name = shstr[name_off:end].decode("latin-1")
        if sh_type == 1 and sec_name.startswith(".text."):
            if sec_size % 16 != 0 or sec_off + sec_size > len(data):
                raise ValueError(f"section {sec_name} has invalid size/offset")
            kname = sec_name[len(".text."):]
            if kname in seen_names:
                raise ValueError(f"duplicate ELF text section {sec_name}")
            seen_names.add(kname)
            raw = data[sec_off:sec_off + sec_size]
            words = [
                lo | (hi << 64)
                for lo, hi in struct.iter_unpack("<QQ", raw)
            ]
            kernels.append((kname, sec_off, sec_size, words))
    return arch, kernels


class RustRefusal(RuntimeError):
    """Rust's scheduler refused a schedule: hazards on its words, or an infeasibility it names. Only this refusal
    may rerun the whole call on Python's scheduler (``rerun_in_python``, which still fails closed when
    ``not_scheduling`` names a record of Rust's that is no scheduling refusal); a missing or stale library,
    another ABI, a crash or any other error stays fail-closed."""

    def __init__(self, message: str, arch: str, classes: collections.Counter,
                 not_scheduling: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.arch = arch
        self.classes = classes
        self.not_scheduling = tuple(not_scheduling)

    def __reduce__(self):
        return type(self), (str(self), self.arch, self.classes, self.not_scheduling)


#: Rust's records that are no scheduling refusal, read from its raw report, so a refusal that has one fails closed
#: and never reruns on Python. Hazards by provenance (or kind): a decode failure, a schema and timing-database arch
#: mismatch, the CFG and BSYNC pairing caps, a malformed or empty CFG and its internal bookkeeping, the verifier's cell
#: capacity. Infeasibilities by the start of their reason: a malformed CFG and the dataflow walks' pass caps.
#: An ELF that Rust cannot authenticate (cfg.elf_auth) is not among them when the ELF itself is the limit (two
#: identical text sections, a form Rust's reader refuses): like an unresolved branch, that is Rust declining to
#: certify control flow it cannot see, which Python's scheduler may answer. Its words-mismatch form is among them
#: (ELF_WORDS_MISMATCH): every input word comes from the very section Rust matches, so only Rust's own words can
#: fail to match. FlowNotSettled covers both Stage 6's wait flow and its outer wait emission rounds.
NOT_SCHEDULING_PROVENANCES = frozenset((
    "decode", "decode.address_count", "arch.mismatch", "cfg.fixpoint_cap", "cfg.bsync_pairing_cap",
    "cfg.malformed", "cfg.empty",
    "cfg.out_of_range_pc", "cell.bounds",
))
NOT_SCHEDULING_KINDS = frozenset(("VerificationUnconverged",))
NOT_SCHEDULING_REASONS = ("MalformedCfg", "RetainedWaitFlowDidNotConverge", "UnexplainedWaitFlowDidNotConverge",
                          "FlowNotSettled")
ELF_WORDS_MISMATCH = "do not match any authenticated ELF text section"
#: what ``not_scheduling`` names for a refusal Rust gave no reason for (the "rust-refused" infeasibility)
NO_REASON = "no reason given"


def not_scheduling(raw_hazards: Sequence[dict[str, Any]], raw_infs: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    """The records of a raw Rust report that are no scheduling refusal, each named by provenance or reason."""
    named = {str(h.get("provenance") or h.get("kind")) for h in raw_hazards
             if h.get("provenance", "") in NOT_SCHEDULING_PROVENANCES or h.get("kind", "") in NOT_SCHEDULING_KINDS
             or (h.get("provenance") == "cfg.elf_auth" and ELF_WORDS_MISMATCH in str(h.get("detail") or ""))}
    for x in raw_infs:
        reason = str(x.get("reason") or "")
        if not reason or reason.startswith(NOT_SCHEDULING_REASONS):
            named.add(reason or NO_REASON)
    return tuple(sorted(named))

#: The whole calls run on Python's scheduler in this process, after a Rust refusal or because Rust has no twin for
#: them (class ``no-twin:<what>``), by (entry point, class, arch, preset). A call counts once under each class its
#: refusal has, so the sum can exceed the number of calls. Python's body of fill_cubin is deleted only once the
#: evidence runs count none.
PYTHON_RERUNS: collections.Counter = collections.Counter()


def refusal_classes(hazards: Sequence[Any], barrier_hazards: Sequence[Any],
                    infeasibilities: Sequence[Any]) -> collections.Counter:
    """A Rust refusal's records by class: ``stall:<kind>``, ``barrier:<kind>`` and ``infeasible:<rule>``."""
    classes: collections.Counter = collections.Counter()
    classes.update(f"stall:{h.kind}" for h in hazards)
    classes.update(f"barrier:{h.kind}" for h in barrier_hazards)
    classes.update(f"infeasible:{x.rule}" for x in infeasibilities)
    return classes


def rerun_in_python(entry: str, arch: str, preset: str, classes: collections.Counter,
                    internal: Sequence[str]) -> None:
    """Let the caller rerun a refused call whole on Python's scheduler: raise RuntimeError, fail-closed, when
    ``internal`` (``not_scheduling``'s names) has any; else count the rerun and say so where the caller sees
    warnings (stderr, unless a caller collects them through floor_shards' diagnostic callback)."""
    import floor_shards
    named = ", ".join(f"{cls} x{n}" for cls, n in sorted(classes.items()))
    if internal:
        raise RuntimeError(f"fail-closed: Rust refused {entry} on {arch} {preset} ({named}) with records that are "
                           f"no scheduling refusal ({', '.join(internal)}), so the call is not rerun on Python")
    arch = arches.canonical_arch(arch, alias=True) or arch   # one key for sm_100 and sm_100a, from either entry
    for cls in classes:
        PYTHON_RERUNS[(entry, cls, arch, preset)] += 1
    floor_shards.diagnostic_write(f"sass_sched: Rust refused {entry} on {arch} {preset} ({named}); rerunning the "
                                  f"whole call on Python's scheduler\n")


def fill_no_twin(mode: str, want_yield: bool, reference_free: Optional[bool]) -> Optional[str]:
    """What a fill_cubin call asks for that Rust has no twin for, else None: the input's yields kept (Rust
    schedules stalls and yields jointly), or a preset with an option (Rust composes none). It reads the call's
    arguments alone. A reference-free fill regenerates the yields whatever ``want_yield`` says."""
    from .words import reference_free_default
    rf = reference_free_default() if reference_free is None else bool(reference_free)
    if not want_yield and not rf:
        return "want_yield=False"
    options = sched_presets.parse(mode, where="fill_cubin").options
    return "".join(f"+{o}" for o in options) or None


def python_from_the_start(entry: str, arch: str, preset: str, no_twin: str) -> None:
    """Count a call that Rust has no twin for among the reruns, as class ``no-twin:<what>``, and say so where
    the caller sees warnings."""
    import floor_shards
    arch = arches.canonical_arch(arch, alias=True) or arch
    PYTHON_RERUNS[(entry, f"no-twin:{no_twin}", arch, preset)] += 1
    floor_shards.diagnostic_write(f"sass_sched: Rust has no twin for {entry} with {no_twin}, so this call on {arch} "
                                  f"{preset} runs on Python's scheduler\n")


def _fill_ladder(arch: str, engine: str, words: Sequence[int], kept: Sequence[int], row_info: _RowInfo, *,
                 elf: Optional[bytes], regenerate: bool, may_regenerate: bool, reference_free: bool = False,
                 any_refusal: bool = False, want_yield: bool = True, edit_refusal: Optional[str] = None,
                 data_dir: Optional[str] = None, bundle: Optional[Any] = None,
                 ) -> tuple[KernelSchedule, Optional[list[int]], Optional[list[Any]], list[str]]:
    """One kernel's schedule: ``kept`` (its words, barriers kept or stripped) unless ``regenerate``, and its
    barriers regenerated from ``words`` where ``may_regenerate`` and fill_ctrl.fallback_verdict says that is the
    fix, or with ``any_refusal`` after every refusal that is a scheduling one. Returns the schedule, its accepted
    words or None, the barrier records that a regeneration answered (None when none ran or it refused), and the
    names of a refused regeneration's records that are no scheduling refusal."""
    import fill_ctrl as _fc

    def schedule(regen: bool) -> tuple[KernelSchedule, Optional[list[int]]]:
        # Only control bits differ between rungs. Regeneration needs the original LDG/MEMBAR waits.
        return _schedule_words_raw(
            arch, engine, words if regen else kept, elf=elf, reference_free=reference_free,
            edit_refusal=edit_refusal, texts=row_info[2], row_info=row_info, want_yield=want_yield,
            want_barriers=regen, compiled_own=False, data_dir=data_dir, bundle=bundle,
        )

    ks, accepted = schedule(regenerate)
    if may_regenerate:
        if any_refusal:
            fire = bool(ks.hazards or ks.barrier_hazards or ks.infeasibilities) and not ks.not_scheduling
        else:
            fire = not ks.infeasibilities and _fc.fallback_verdict(ks, texts=row_info[2], arch=arch)[0]
        if fire:
            again, accepted_again = schedule(True)
            if again.hazards or again.barrier_hazards or again.infeasibilities:
                return ks, accepted, None, list(again.not_scheduling)
            return again, accepted_again, list(ks.barrier_hazards), []
    return ks, accepted, None, []


def check_fill(mode: str) -> str:
    """The engine mode of ``mode``, or ValueError where a default fill_cubin takes another path than fill_words: a
    preset that goes below NVIDIA's spacing or is not verified, the reference-free switch, or SASS_SCHED_RS=0."""
    from .words import reference_free_default
    if not enabled():
        raise ValueError("SASS_SCHED_RS=0 turns the Rust scheduler off")
    spec = sched_presets.parse(mode, where="fill_words")
    if spec.lowerings or spec.preset.finish != "none" or spec.preset.base == "raw" or not spec.preset.estimates:
        raise ValueError(f"fill_words has no twin of fill_cubin's ladder for {spec.spelling!r}")
    if reference_free_default():
        raise ValueError("fill_words has no twin of a reference-free fill_cubin")
    return spec.engine


def fill_words(arch: str, mode: str, words: Sequence[int], *, elf: Optional[bytes] = None, any_refusal: bool = False,
               ) -> tuple[KernelSchedule, Optional[list[int]], bool, tuple[str, ...]]:
    """Schedule one kernel's 128-bit ``words`` as ``fill_cubin`` does by default under ``mode``, and write nothing:
    (the schedule, its accepted words or None when Rust refuses, whether its barriers were regenerated, the names of
    a refusal's records that are no scheduling refusal). With such a name fill_cubin fails closed, where any other
    refusal may be planned again on Python. ``elf`` is the cubin that holds exactly these words, for its branch
    targets. ``any_refusal`` lets a refused kernel's barriers be regenerated whatever refused it, for a caller whose
    other planner regenerates them all; fill_cubin does so only for fill_ctrl.FALLBACK_CLASSES.
    ValueError where check_fill raises it."""
    import fill_ctrl as _fc
    engine = check_fill(mode)
    ensure_ready()
    check_preset(engine)
    check_knobs()
    words, policy = checked_words(words), _fc.barrier_policy()
    regenerate = policy == _fc.POLICY_REGEN
    ks, accepted, answered, internal = _fill_ladder(
        arch, engine, words, words, _decode_row_info(arch, words), elf=elf, regenerate=regenerate,
        may_regenerate=policy == _fc.POLICY_LADDER, any_refusal=any_refusal,
        edit_refusal=edit_suspension.suspension_message(arch) if edit_suspension.edit_suspended(arch) else None)
    regenerated = regenerate or answered is not None
    if ks.hazards or ks.barrier_hazards or ks.infeasibilities:
        return ks, None, regenerated, tuple(sorted({*ks.not_scheduling, *internal}))
    return ks, accepted, regenerated, ()


def fill_cubin(
    cubin_in: str,
    cubin_out: Optional[str] = None,
    mode: str = sched_presets.DEFAULT,
    want_yield: bool = True,
    want_barriers: bool = False,
    strip_barriers: bool = False,
    fail_on_hazard: bool = True,
    artifacts: Optional[Any] = None,
    barrier_flavor: Optional[str] = None,
    reference_free: Optional[bool] = None,
) -> FillReport:
    """Rust implementation of `sass_sched.fill_cubin` when `SASS_SCHED_RS=1`. Any hazard or infeasibility raises
    RustRefusal before anything is written, whatever ``fail_on_hazard`` says (kept for the caller's signature):
    sass_sched.fill_cubin then reruns the call on Python, which honours it."""
    import fill_ctrl as _fc
    import sched_rs_bridge
    from .words import reference_free_default

    spec = sched_presets.parse(mode, where="fill_cubin")
    engine = spec.engine
    if engine == "unsafe_measured":
        raise ValueError(
            f"fill_cubin refuses {spec.alias or spec.spelling!r}: it is an inline-SASS block option only"
        )
    if spec.lowerings and cubin_out:
        raise ValueError(
            f"fill_cubin will not write {spec.spelling!r}: some of its reads sit below NVIDIA's contract"
        )
    if strip_barriers and cubin_out and not want_barriers:
        raise RuntimeError("refusing to write a cubin with stripped barriers and no regeneration (want_barriers=False)")
    verified = spec.preset.base != "raw" and spec.preset.estimates
    if cubin_out and not verified and os.environ.get("SASS_SCHED_WRITE_EXACT") != "1":
        raise RuntimeError(
            f"refusing to WRITE a non-conservative schedule: mode={engine!r} predictions are unverified. "
            "Set SASS_SCHED_WRITE_EXACT=1 to write an experiment cubin."
        )
    rf = reference_free_default() if reference_free is None else bool(reference_free)
    if rf and barrier_flavor is not None:
        raise RuntimeError(f"barrier_flavor={barrier_flavor!r} conflicts with reference_free")
    if rf:
        want_barriers = True
        want_yield = True
    use_ladder = (
        verified and not spec.lowerings and spec.preset.finish == "none"
        and not want_barriers and not strip_barriers
    )
    policy = _fc.barrier_policy(barrier_flavor) if use_ladder else None
    if not use_ladder and barrier_flavor is not None:
        raise RuntimeError(f"barrier_flavor={barrier_flavor!r} conflicts with explicit flavor settings")

    # Pre-check the preset, knobs, and native library before touching any files.
    ensure_ready()
    check_preset(engine)
    check_knobs()
    data_dir = artifacts.data_dir if artifacts is not None else None

    with open(cubin_in, "rb") as f:
        elf_bytes = f.read()
    arch, kernels = _elf64_cubin_kernels(elf_bytes)
    edit_refusal = edit_suspension.suspension_message(arch) if edit_suspension.edit_suspended(arch) else None

    results: dict[str, KernelSchedule] = {}
    accepted_by_sec: list[Optional[list[int]]] = []
    flavors: dict[str, str] = {}
    fallbacks: dict[str, list[Any]] = {}
    hazards: list[Hazard] = []
    bhazards: list[Any] = []
    guessed_rw: dict[str, list[str]] = {}
    # the records no scheduling refusal of the kernels refused, from every rung that ran (not_scheduling)
    internal: set[str] = set()
    st_n = st_eq = st_under = y_eq = 0
    patches: list[tuple[int, int]] = []

    regenerate = bool(want_barriers or policy == _fc.POLICY_REGEN)
    if rf:
        flavor = _fc.FLAVOR_REFFREE
    elif regenerate:
        flavor = _fc.FLAVOR_REGEN
    else:
        flavor = _fc.FLAVOR_STRIPPED if strip_barriers else _fc.FLAVOR_KEEP

    for kname, _sec_off, _sec_size, raw_words in kernels:
        row_info = _decode_row_info(arch, raw_words)
        sched_input = _strip_barrier_words(raw_words, row_info[1]) if (not rf and strip_barriers) else raw_words
        # rung_internal: those of a rung the kernel ran and did not keep, and of the extra verify
        ks, acc_words, answered, rung_internal = _fill_ladder(
            arch, engine, raw_words, sched_input, row_info, elf=elf_bytes, regenerate=regenerate,
            may_regenerate=policy == _fc.POLICY_LADDER, reference_free=rf, want_yield=want_yield,
            edit_refusal=edit_refusal, data_dir=data_dir, bundle=artifacts)
        flavors[kname] = flavor
        if answered is not None:
            fallbacks[kname] = answered
            flavors[kname] = _fc.FLAVOR_REGEN

        if cubin_out and not verified:
            check_words = acc_words if acc_words is not None else sched_input
            ext_hz, ext_bh = verify_words(
                arch, "conservative", check_words, elf=elf_bytes, data_dir=data_dir, bundle=artifacts,
                internal=rung_internal,
            )
            ks.hazards.extend(ext_hz)
            ks.barrier_hazards.extend(ext_bh)

        results[kname] = ks
        accepted_by_sec.append(acc_words)
        if ks.hazards or ks.barrier_hazards or ks.infeasibilities:
            internal.update(ks.not_scheduling, rung_internal)
        if ks.guessed_rw:
            guessed_rw[kname] = list(ks.guessed_rw)
        hazards.extend(ks.hazards)
        bhazards.extend(ks.barrier_hazards)
        for i, w in enumerate(raw_words):
            in_stall = ctrl.get(w, "stall")
            in_yield = ctrl.get(w, "yield")
            st_n += 1
            st_eq += ks.stalls[i] == in_stall
            st_under += ks.stalls[i] < in_stall
            y_eq += ks.yields[i] == in_yield

    infeasible = [(kname, x) for kname, ks in results.items() for x in ks.infeasibilities]
    # A refusal even with fail_on_hazard=False: sass_sched.fill_cubin then reruns the call on Python, whose own
    # report (and, with that consent, its words) the caller gets, exactly as with the switch off.
    if hazards or bhazards or infeasible:
        first = hazards[0] if hazards else bhazards[0] if bhazards else infeasible[0]
        raise RustRefusal(
            f"fail-closed: {len(hazards)} stall + {len(bhazards)} barrier hazard sites"
            + (f" and {len(infeasible)} infeasibilities" if infeasible else "")
            + f", refusing to write output (first: {first})",
            arch, refusal_classes(hazards, bhazards, [x for _, x in infeasible]), sorted(internal),
        )
    # the guessed-rw notes only of a schedule Rust accepted, never of an attempt it refused
    for kname, ops in guessed_rw.items():
        import floor_shards
        floor_shards.diagnostic_write(
            f"sass_sched: {kname}: scheduled on a GUESSED R/W "
            f"model for {ops} (SASS_RW_ALLOW_GUESS=1); "
            f"the output is marked guessed-rw\n"
        )

    n_patched = 0
    if cubin_out:
        # every kernel here is clean and has Rust's accepted words (any hazard, and a report without words,
        # refused above, fail_on_hazard or not)
        for idx, (kname, sec_off, _sec_size, raw_words) in enumerate(kernels):
            new_his = [w >> 64 for w in accepted_by_sec[idx]]
            if len(new_his) != len(raw_words):
                raise RuntimeError(f"internal error: section {kname} packed length {len(new_his)} != {len(raw_words)}")
            out_words = [((int(w) & _LO64_MASK) | (int(hi) << 64)) for w, hi in zip(raw_words, new_his)]
            sched_rs_bridge.decode(arch, out_words, check_legality=True)
            edit_suspension.refuse_changed_words(arch, [w >> 64 for w in raw_words], new_his, "fill_cubin")
            for i, hi in enumerate(new_his):
                patches.append((sec_off + i * 16 + 8, hi))
        dest = os.path.realpath(cubin_out)
        keep_mode = os.stat(dest).st_mode & 0o7777 if os.path.exists(dest) else None
        out_buf = bytearray(elf_bytes)
        for pos, hi in patches:
            struct.pack_into("<Q", out_buf, pos, hi)
        with atomic_open(dest, mode=keep_mode, fsync=False) as f:
            f.write(out_buf)
        n_patched = len(patches)

    return FillReport(
        kernels=results,
        n_instructions=st_n,
        n_patched=n_patched,
        hazards=hazards,
        barrier_hazards=bhazards,
        stall_exact=st_eq / max(st_n, 1),
        stall_under=st_under / max(st_n, 1),
        yield_match=y_eq / max(st_n, 1),
        barrier_flavors=flavors,
        ladder_fallbacks=fallbacks,
        barrier_policy=policy,
        guessed_rw=guessed_rw,
    )


def optimize(request, *, arch=None, words=()):
    """Run the Rust editor planner. Scheduling and verification remain separate."""
    import sched_rs_bridge
    return sched_rs_bridge.optimize(request, arch=arch, words=words)
