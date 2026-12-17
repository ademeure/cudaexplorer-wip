"""Register-file bank/reuse model (docs/BANK_MODEL.md, REGISTER_BANKS.md).

Inputs are exact: 128-bit encodings, schema reuse ports, nvdisasm GPR marks and the CFG. MUST
entries count proven hits, MAY entries report hazards; unmapped ports fail closed where an entry
could hit. Writes keep entries so stale hazards stay visible. No law means no numbers. One warp
only: other warps evicting entries or sharing bank ports are not modelled.

Start at ``analyze``: ``_walk_rows`` runs each row's facts (``_row_facts``) through the reuse
entries (``_Reuse``), then ``_time_regions`` times each straight-line region with
bank_timing.py. ``law_for`` loads and validates bank_law.json: an arch's own entry, else the
shared law every other SM arch follows by the owner's ruling (``Law.law_from`` names its entry).
An own entry with ``"rules": "shared"`` (sm_100a) keeps its silicon and evidence and takes every
rule from the shared law."""
from __future__ import annotations

import array
import bisect
import ctypes
import hashlib
import json
import os
import re
import struct
import threading
from collections import Counter, namedtuple
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from rsi_core import forksafe

from . import _kscope_native, bank_timing

SCHEMA = "kernelscope/sass_banks@1"
LAW_SCHEMA = "kernelscope/bank_law@1"
LAW_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "bank_law.json")
PORT_NAMES = "ABCD"
RZ = 255

__all__ = ["SCHEMA", "LAW_SCHEMA", "LAW_PATH", "Law", "LawError",
           "PortsUnavailable", "Listing", "law_for", "known_laws", "shared_law",
           "port_map_arch", "schema_ports", "listing_from_flow", "join_rows", "analyze",
           "row_view"]


class LawError(ValueError):
    """The law file, or the arch's entry in it, cannot be applied."""


class PortsUnavailable(RuntimeError):
    """The arch schema's port map (reuse_ports) cannot be loaded."""


_DOC = frozenset({"doc", "note"})
_SECTION_KEYS = {
    "banks": frozenset({"count", "of"}),
    "reads": frozenset({"distinct", "wide", "forms", "late_roots", "measured"}),
    "reuse": frozenset({"key", "depth", "clear_on_unflagged_read",
                        "write_invalidates", "bc_either", "wide",
                        "clear_on_yield", "yield_row_hits"}),
    "overlap": frozenset({"rule", "issue_floor", "collectors", "early",
                          "late_offset", "prefetch", "split",
                          "split_flagged", "operand_lookahead"}),
}
_REQUIRED = (*_SECTION_KEYS, "block_entry")
_ARCH_KEYS = frozenset(_REQUIRED) | {"silicon", "status", "evidence", "assumed",
                                     "port_overrides"} | _DOC
#: an own entry on the shared law's rules states no rule of its own
_RULES_SHARED_KEYS = frozenset({"silicon", "status", "evidence", "rules"}) | _DOC
#: allowed values (type and value) per rule; anything else refuses
_FIXED = {
    ("banks", "of"): ("mod",),
    ("reads", "distinct"): (True, "triple_twice", "triple_late"),
    ("reads", "wide"): ("each_register",),
    ("reads", "forms"): ("ported", "all"),
    ("reuse", "key"): ("port_bank",),
    ("reuse", "depth"): (1,),
    ("reuse", "wide"): (None, "each_half"),
    ("reuse", "yield_row_hits"): ("served", "value_only"),
    ("overlap", "rule"): ("queue", "prefetch1"),
}
_BOOLS = {("reuse", "clear_on_unflagged_read"), ("reuse", "write_invalidates"),
          ("reuse", "bc_either"), ("reuse", "clear_on_yield")}
#: overlap keys each rule requires; a key of the other rule refuses
_RULE_KEYS = {
    "queue": frozenset({"collectors"}),
    "prefetch1": frozenset({"early", "late_offset", "prefetch", "split",
                            "split_flagged"}),
}
_SPLITS = {"IMAD.WIDE": ("half_rows_bypass",)}
#: an arch sass-isa does not generate -> the schema whose port map reads its SASS. sm_86: of
#: 2,594 distinct words of the KernelScope test kernels built for sm_86, every one but I2FP
#: (an sm_86 form, 27 words) disassembles as sm_80 to the same text and routes through the sm_80
#: port map; an I2FP row is unknown there, never guessed (tests/test_bank_all_sm.py)
PORT_MAP_FALLBACK = {"sm_86": "sm_80"}
#: the top-level ``shared`` block: the law every SM arch without its own entry follows
_SHARED_KEYS = frozenset({"law", "status", "ruling", "evidence", "issue_floor"}) | _DOC
_SM_ARCH = re.compile(r"sm_[0-9]{2,3}[af]?")


@dataclass(frozen=True)
class Law:
    """One arch's law, validated. ``floor`` is the solo-warp issue gap at stall 0/1 by the
    raw control bit 109 (``y0``: bit 109 = 0, yield set); stall >= 2 issues its stall later."""
    arch: str
    silicon: str
    status: str
    evidence: dict
    assumed: tuple
    nbanks: int
    forms: str
    clear_unflagged: bool
    write_invalidates: bool
    bc_either: bool
    wide_reuse: Optional[str]
    yield_clears: bool
    collectors: int
    floor: Tuple[float, float]
    overrides: Dict[Tuple[str, int], int]
    digest: str
    #: a register named by three source slots costs two reads (``triple_twice``)
    merge3: bool = False
    #: a register named by three source slots is one read, taken at issue + ``late_offset``
    #: (``triple_late``)
    late3: bool = False
    late_roots: FrozenSet[str] = frozenset()
    #: a row with bit 109 = 0 gets a hit's value but still reads the file (reuse.yield_row_hits
    #: "value_only"); the shipped law has "served", so this is False
    yield_hits_read: bool = False
    rule: str = "queue"
    early: int = 0
    operand_lookahead: int = 0
    late_offset: int = 0
    split_wide: bool = False
    ov_variants: FrozenSet[str] = frozenset()
    #: opcode roots the law measured (None: all); a stall elsewhere is an estimate
    measured: Optional[FrozenSet[str]] = None
    #: the shipped law takes its floor from sass-isa's timing law
    floor_source: str = "bank_law.json"
    #: the entry whose rules this arch follows when it has none of its own (the shared law)
    law_from: Optional[str] = None
    #: why it follows them: the owner's ruling, in words
    ruling: Optional[str] = None
    #: the arch has an entry of its own (its own silicon measured)
    own_entry: bool = True

    def summary(self) -> dict:
        fl = self.floor
        out = {"arch": self.arch, "status": self.status, "evidence": self.evidence,
               "assumed": list(self.assumed), "banks": self.nbanks,
               "forms": self.forms, "rule": self.rule,
               "issue_floor": fl[0] if fl[0] == fl[1]
               else {"y0": fl[0], "y1": fl[1]},
               "issue_floor_source": self.floor_source,
               "bc_either": self.bc_either, "wide_reuse": self.wide_reuse,
               "clear_on_yield": self.yield_clears,
               "merge": "triple_late" if self.late3 else "triple_twice" if self.merge3
               else "distinct",
               "measured": "all" if self.measured is None
               else sorted(self.measured),
               "digest": self.digest}
        # an arch on the shared law has no silicon of its own behind the rules
        if self.own_entry:
            out["silicon"] = self.silicon
        if self.law_from is not None:
            out["law_from"] = self.law_from
        if self.rule == "queue":
            out["collectors"] = self.collectors
        else:
            out.update(early=self.early, late_offset=self.late_offset,
                       late_roots=sorted(self.late_roots),
                       yield_row_hits="value_only" if self.yield_hits_read
                       else "served",
                       split=["IMAD.WIDE"] if self.split_wide else [])
            if self.operand_lookahead:
                out["operand_lookahead"] = self.operand_lookahead
        return out


_LAW_LOCK = forksafe.fresh(threading.Lock())
_LAW_CACHE: Dict[str, tuple] = forksafe.fresh({})


def _law_file(path: str) -> dict:
    from .statkey import from_stat
    try:
        st = os.stat(path)
    except OSError as e:
        raise LawError(f"no law file at {path}: {e.strerror}")
    ident = from_stat(st)
    with _LAW_LOCK:
        hit = _LAW_CACHE.get(path)
        if hit is not None and hit[0] == ident:
            return hit[1]
    try:
        with open(path, "rb") as f:
            raw = f.read()
        data = json.loads(raw)
    except (OSError, ValueError) as e:
        raise LawError(f"cannot read the law file {path}: {e}")
    if not isinstance(data, dict) or data.get("schema") != LAW_SCHEMA:
        raise LawError(f"{path} is not a {LAW_SCHEMA} file")
    if not isinstance(data.get("archs"), dict):
        raise LawError(f"{path} has no 'archs' table")
    extra = sorted(set(data) - {"schema", "archs", "shared"} - _DOC)
    if extra:
        # A top-level rule would apply to every arch, so an unknown one refuses them all.
        raise LawError(f"{path}: unknown top-level field(s) {extra}; this "
                       f"model refuses a rule it does not implement")
    data = dict(data, _sha=hashlib.sha256(raw).hexdigest()[:16])
    try:
        kept = from_stat(os.stat(path)) == ident
    except OSError:
        kept = False
    if kept:                             # a file rewritten during the read is read again
        with _LAW_LOCK:
            _LAW_CACHE[path] = (ident, data)
    return data


def law_file_problem(path: Optional[str] = None) -> Optional[str]:
    """Why the law file cannot be read, in words (None when it can)."""
    try:
        _law_file(path or LAW_PATH)
    except LawError as e:
        return str(e)
    return None


def known_laws(path: Optional[str] = None) -> List[str]:
    """The archs the law file has an entry of their own for (empty when unreadable)."""
    try:
        return sorted(_law_file(path or LAW_PATH)["archs"])
    except LawError:
        return []


def _shared_block(data: dict) -> Optional[dict]:
    """The file's validated ``shared`` block, or None when it has none; a malformed one refuses."""
    sh = data.get("shared")
    if sh is None:
        return None
    if not isinstance(sh, dict):
        raise LawError("the shared law is not an object")
    extra = sorted(set(sh) - _SHARED_KEYS)
    if extra:
        raise LawError(f"shared: unknown field(s) {extra}; this model refuses a rule it "
                       f"does not implement")
    src = sh.get("law")
    if not isinstance(src, str) or not isinstance(data["archs"].get(src), dict):
        raise LawError(f"shared.law={src!r} must name an entry of 'archs' "
                       f"({', '.join(sorted(data['archs'])) or 'none'})")
    if "rules" in data["archs"][src]:
        raise LawError(f"shared.law={src!r} names an entry whose rules are themselves the shared law's")
    if data["archs"][src].get("port_overrides"):
        # an override names a variant of the lender's own schema, not of another arch's
        raise LawError(f"shared.law={src!r} names an entry with port_overrides, which name "
                       f"{src}'s schema variants")
    _choice("shared", "status", sh.get("status"), ("ruling",))
    if not isinstance(sh.get("ruling"), str) or not sh["ruling"].strip():
        raise LawError("shared.ruling must say whose ruling applies the law, in words")
    if not isinstance(sh.get("evidence", {}), dict):
        raise LawError("shared: 'evidence' must be an object")
    _issue_floor("shared", sh)
    return sh


def shared_law(path: Optional[str] = None) -> Optional[dict]:
    """The shared law for ``/api/status``: the entry it applies (None when the file has none or
    cannot be read); a malformed block gives ``{"refused": why}``."""
    try:
        data = _law_file(path or LAW_PATH)
    except LawError:
        return None
    try:
        sh = _shared_block(data)
    except LawError as e:
        return {"refused": str(e)}
    if sh is None:
        return None
    try:
        law_for(sh["law"], path)          # the entry it applies must itself validate
    except LawError as e:
        return {"refused": f"the shared law's entry {sh['law']} is refused: {e}"}
    return {"law": sh["law"], "applies_to": "every SM arch without its own entry"}


def _num(v, what: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not (lo <= float(v) <= hi):
        raise LawError(f"{what}={v!r} must be a number in [{lo}, {hi}]")
    return float(v)


def _int_in(v, lo=float("-inf"), hi=float("inf")) -> bool:
    """An int (never a bool) in ``[lo, hi]``."""
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def _choice(arch: str, what: str, v, allowed) -> None:
    # Compare types too: true is not 1, "1" is not 1.
    if not any(type(v) is type(a) and v == a for a in allowed):
        raise LawError(f"{arch}: {what}={v!r} is not a rule this model implements "
                       f"(it knows {list(allowed)})")


def _timing_floor(arch: str):
    """((y0, y1), source, digest) from sass-isa's timing law, or None."""
    try:
        from . import pipemodel
        T = pipemodel.timing()
        iss = (T.entry(arch) or {}).get("issue") or {}
        y0, y1 = iss.get("gap_stall1_y0"), iss.get("gap_stall1_y1")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (y0, y1)):
            return None
        st = (iss.get("_prov") or {}).get("status")
        if st not in ("CONFIRMED", "measured"):
            return None          # only a silicon measurement replaces the file's floor
        return (float(y0), float(y1)), f"sass-isa/timing/law.json ({st})", T.law_digest()
    except Exception:            # the fallback is this file's own floor
        return None


def law_for(arch: str, path: Optional[str] = None) -> Law:
    """The validated law of ``arch``: its own entry, else the shared law (``law_from`` set,
    status ``ruling``). Raises :class:`LawError` when neither applies (not an SM arch, no
    shared law) or for any field or value this model does not implement."""
    data = _law_file(path or LAW_PATH)
    entry, sh, own = data["archs"].get(arch), None, None
    if isinstance(entry, dict) and "rules" in entry:
        own = _rules_shared(arch, entry)
        sh = _shared_block(data)
        if sh is None:
            raise LawError(f"{arch}: its rules are the shared law's and the file has no shared law")
        entry = data["archs"][sh["law"]]
    elif entry is None:
        have = ", ".join(sorted(data["archs"])) or "none"
        if not _SM_ARCH.fullmatch(str(arch)):
            raise LawError(f"no register-bank law for {arch}: not an SM arch (laws: {have})")
        sh = _shared_block(data)
        if sh is None:
            raise LawError(f"no register-bank law for {arch} (laws: {have}; no shared law)")
        entry = data["archs"][sh["law"]]
    # a shared law's refusals name the entry they come from
    src = sh["law"] if sh is not None else arch
    if not isinstance(entry, dict):
        raise LawError(f"{src}: the law entry is not an object")
    _check_fields(src, entry)
    count = entry["banks"].get("count")
    if not _int_in(count, 1, 16):
        raise LawError(f"{src}: banks.count={count!r} must be 1..16")
    roots, measured = _read_forms(src, entry["reads"])
    ov = entry["overlap"]
    rule, k, early, late_off, split_wide = _overlap_rule(src, ov)
    if entry["reads"]["distinct"] == "triple_late" and rule != "prefetch1":
        raise LawError(f"{src}: reads.distinct 'triple_late' needs overlap.rule 'prefetch1': "
                       f"the {rule} rule has no late read cycle")
    # an arch on the shared law falls back to the shared floor, never to the lender's own
    floor = _issue_floor(src, ov) if sh is None else _issue_floor("shared", sh)
    floor_source = "bank_law.json" if sh is None else \
        f"bank_law.json shared.issue_floor (no measured issue gaps of {arch} from sass-isa/timing/law.json apply)"
    digest = data["_sha"]
    if path is None:
        # The issue gaps come from the timing law (sass-isa/timing/law.json); no bank cell
        # tests the floor, so this file's issue_floor is only the fallback.
        tf = _timing_floor(arch)
        if tf is not None:
            floor, floor_source = tf[0], tf[1]
            digest = f"{digest}+{tf[2]}"
    overrides = _port_overrides(src, entry)
    assumed = entry.get("assumed") or []
    if not isinstance(assumed, list) or not all(isinstance(a, str)
                                                for a in assumed):
        raise LawError(f"{src}: 'assumed' must be a list of field names")
    ev = (own or entry).get("evidence") or {}
    if not isinstance(ev, dict):
        raise LawError(f"{arch if own else src}: 'evidence' must be an object")
    if sh is not None:
        # the lender's issue floor is not this arch's, so its evidence goes too
        ev = {a: b for a, b in ev.items() if a != "issue_floor"}
        ev.update({f"shared.{a}": b for a, b in (sh.get("evidence") or {}).items()})
    mine = entry if sh is None else own
    return Law(arch=arch, silicon=str(mine.get("silicon") or "?") if mine else "",
               status=str(mine.get("status") or "?") if mine else sh["status"],
               law_from=None if sh is None else src, own_entry=mine is not None,
               ruling=None if sh is None else sh["ruling"],
               evidence={str(a): str(b) for a, b in ev.items()},
               assumed=tuple(assumed), nbanks=count,
               forms=entry["reads"]["forms"],
               clear_unflagged=entry["reuse"]["clear_on_unflagged_read"],
               write_invalidates=entry["reuse"]["write_invalidates"],
               bc_either=entry["reuse"]["bc_either"],
               wide_reuse=entry["reuse"]["wide"],
               yield_clears=entry["reuse"]["clear_on_yield"],
               collectors=k, floor=floor, overrides=overrides,
               digest=digest, floor_source=floor_source,
               merge3=entry["reads"]["distinct"] == "triple_twice",
               late3=entry["reads"]["distinct"] == "triple_late",
               late_roots=frozenset(roots),
               yield_hits_read=entry["reuse"]["yield_row_hits"] == "value_only",
               rule=rule, early=early, late_offset=late_off,
               operand_lookahead=ov.get("operand_lookahead", 0),
               split_wide=split_wide,
               ov_variants=frozenset(v for v, _o in overrides),
               measured=None if measured == "all" else frozenset(measured))


def _rules_shared(arch: str, entry: dict) -> dict:
    """An own entry on the shared law's rules: its silicon, status and evidence, and no rule."""
    if entry.get("rules") != "shared":
        raise LawError(f"{arch}: rules={entry.get('rules')!r} must be 'shared'")
    extra = sorted(set(entry) - _RULES_SHARED_KEYS)
    if extra:
        raise LawError(f"{arch}: field(s) {extra} beside 'rules': 'shared'; an entry on the shared "
                       f"law's rules states no rule of its own")
    _choice(arch, "status", entry.get("status"), ("measured",))
    return entry


def _check_fields(arch: str, entry: dict) -> None:
    """Every field and fixed-choice rule of an entry is one this model implements."""
    bad = sorted(set(entry) - _ARCH_KEYS)
    if bad:
        raise LawError(f"{arch}: unknown law field(s) {bad}; this model "
                       f"refuses a rule it does not implement")
    for k in _REQUIRED:
        if k not in entry:
            raise LawError(f"{arch}: the law has no '{k}'")
    for sec, keys in _SECTION_KEYS.items():
        s = entry[sec]
        if not isinstance(s, dict):
            raise LawError(f"{arch}: '{sec}' is not an object")
        extra = sorted(set(s) - keys - _DOC)
        if extra:
            raise LawError(f"{arch}: unknown {sec} field(s) {extra}; this "
                           f"model refuses a rule it does not implement")
    for (sec, k), allowed in _FIXED.items():
        _choice(arch, f"{sec}.{k}", entry[sec].get(k), allowed)
    for sec, k in _BOOLS:
        if not isinstance(entry[sec].get(k), bool):
            raise LawError(f"{arch}: {sec}.{k} must be true or false")
    _choice(arch, "block_entry", entry["block_entry"], ("reset",))


def _opcode_names(v) -> bool:
    return isinstance(v, list) and all(isinstance(r, str) and r.isalnum() and r.upper() == r
                                       for r in v)


def _read_forms(arch: str, reads: dict):
    """-> (late_roots, measured): opcode-name lists, measured also "all"."""
    roots = reads.get("late_roots")
    if not _opcode_names(roots):
        raise LawError(f"{arch}: reads.late_roots must be a list of opcode "
                       f"names (e.g. [\"MUFU\"]), got {roots!r}")
    measured = reads.get("measured")
    if measured != "all" and not (measured and _opcode_names(measured)):
        raise LawError(f"{arch}: reads.measured must be \"all\" or a list of "
                       f"opcode names (e.g. [\"FFMA\"]), got {measured!r}")
    return roots, measured


def _overlap_rule(arch: str, ov: dict):
    """-> (rule, collectors, early, late_offset, split_wide) of ``overlap``; each rule takes
    only its own keys."""
    rule = ov["rule"]
    optional = {"operand_lookahead"} if rule == "prefetch1" else set()
    extra = sorted((set(ov) - _DOC - {"rule", "issue_floor"} - optional)
                   ^ _RULE_KEYS[rule])
    if extra:
        raise LawError(f"{arch}: overlap.rule {rule!r} takes "
                       f"{sorted(_RULE_KEYS[rule])} (and issue_floor); "
                       f"these are missing or belong to another rule: {extra}")
    if rule == "queue":
        k = ov.get("collectors")
        if not _int_in(k, 1, 16):
            raise LawError(f"{arch}: overlap.collectors={k!r} must be 1..16")
        return rule, k, 0, 0, False
    for name in ("early", "late_offset"):
        if not _int_in(ov.get(name), 0, 4):
            raise LawError(f"{arch}: overlap.{name}={ov.get(name)!r} must be 0..4")
    if "operand_lookahead" in ov and not _int_in(ov["operand_lookahead"], 1, 4):
        raise LawError(f"{arch}: overlap.operand_lookahead must be 1..4")
    _choice(arch, "overlap.prefetch", ov.get("prefetch"), ("clean_per_bank",))
    sp = ov.get("split")
    if not isinstance(sp, dict) or any(
            f not in _SPLITS or v not in _SPLITS[f]
            for f, v in sp.items() if f not in _DOC):
        raise LawError(f"{arch}: overlap.split={sp!r} is not a rule this "
                       f"model implements (it knows {_SPLITS})")
    _choice(arch, "overlap.split_flagged", ov.get("split_flagged"), ("estimate",))
    return rule, 0, ov["early"], ov["late_offset"], "IMAD.WIDE" in sp


def _issue_floor(arch: str, ov: dict) -> Tuple[float, float]:
    """``issue_floor`` of ``ov`` (an entry's ``overlap``, or the shared block) as (y0, y1): one
    number for both, or one per bit 109."""
    fl = ov.get("issue_floor")
    if isinstance(fl, dict):
        if set(fl) - {"y0", "y1"} - _DOC or not {"y0", "y1"} <= set(fl):
            raise LawError(f"{arch}: overlap.issue_floor must name y0 and y1")
        return tuple(_num(fl[k], f"issue_floor.{k}", 1, 4) for k in ("y0", "y1"))
    f = _num(fl, f"{arch}: overlap.issue_floor", 1, 4)
    return (f, f)


def _port_overrides(arch: str, entry: dict) -> Dict[Tuple[str, int], int]:
    overrides: Dict[Tuple[str, int], int] = {}
    for o in entry.get("port_overrides") or []:
        if not isinstance(o, dict) or not isinstance(o.get("variant"), str) \
                or not _int_in(o.get("operand")) or o.get("port") not in (0, 1, 2, 3):
            raise LawError(f"{arch}: a port override needs variant, operand "
                           f"and port 0..3: {o!r}")
        extra = set(o) - {"variant", "operand", "port", "evidence"} - _DOC
        if extra:
            raise LawError(f"{arch}: unknown port-override field(s) "
                           f"{sorted(extra)}")
        overrides[(o["variant"], o["operand"])] = o["port"]
    return overrides


def port_map_arch(arch: str) -> str:
    """The arch whose schema gives ``arch``'s port map: itself, or its PORT_MAP_FALLBACK."""
    return PORT_MAP_FALLBACK.get(arch, arch)


def schema_ports(arch: str, law: Optional["Law"] = None):
    """``ports(ic) -> RowPorts`` of ``arch``'s schema (its PORT_MAP_FALLBACK's for an arch
    sass-isa does not generate) via ``_extern``. Raises
    :class:`PortsUnavailable`, also when ``law`` needs ``RowPorts.mnemonic`` (late reads,
    the IMAD.WIDE split) and this reuse_ports predates it: those rules would silently not apply."""
    try:
        from . import _extern
        mod = _extern.import_from_tools(_extern.tools_dir(), "reuse_ports",
                                        PortsUnavailable)
        rp = mod.load(port_map_arch(str(arch)), root=_extern.solver_root())
    except PortsUnavailable:
        raise
    except Exception as e:                       # refusal in words
        raise PortsUnavailable(f"the {arch} port map (sass-isa reuse_ports) "
                               f"is unavailable: {e}")
    if law is not None and (law.late_roots or law.split_wide
                            or law.measured is not None) and \
            not hasattr(getattr(mod, "RowPorts", None), "mnemonic"):
        raise PortsUnavailable(
            f"the {arch} law names forms (late reads, IMAD.WIDE, the measured "
            f"forms) but this sass-isa reuse_ports "
            f"({getattr(mod, '__file__', '?')}) predates RowPorts.mnemonic")
    return rp.ports


@dataclass
class Listing:
    """One function's rows in flow order; ``reset[i]``: row i starts a straight-line region."""
    ics: List[Optional[int]]
    reads: List[FrozenSet[int]]
    writes: List[FrozenSet[int]]
    reset: List[bool]

    def __post_init__(self):
        n = len(self.ics)
        if not (len(self.reads) == len(self.writes) == len(self.reset) == n):
            raise ValueError("listing columns differ in length")


#: edge kinds that keep the straight line; a call, taken branch or convergence edge is a join
_CARRY_EDGES = frozenset({"ft", "brft", "sync"})


def _gpr(name) -> Optional[int]:
    if isinstance(name, str) and len(name) > 1 and name[0] == "R" \
            and name[1:].isdigit():
        return int(name[1:])
    return None


def listing_from_flow(ics: Sequence[Optional[int]], rw: Sequence, regs:
                      Sequence[str], blocks: Sequence, edges: Sequence
                      ) -> Listing:
    """A :class:`Listing` from a ``sassflow@1`` flow's arrays (``rw`` per row
    ``[[column, 0 W | 1 R | 2 RW], ...]``). Raises ValueError on a malformed flow."""
    n = len(ics)
    if len(rw) != n:
        raise ValueError(f"rw has {len(rw)} rows, the listing {n}")
    col = [_gpr(r) for r in regs]
    reads: List[FrozenSet[int]] = []
    writes: List[FrozenSet[int]] = []
    for i, marks in enumerate(rw):
        rd, wr = set(), set()
        for m in marks or ():
            if not isinstance(m, (list, tuple)) or len(m) != 2:
                raise ValueError(f"row {i}: a mark is not [column, code]")
            ci, code = m
            if not _int_in(ci, 0, len(col) - 1) or code not in (0, 1, 2):
                raise ValueError(f"row {i}: bad mark {m!r}")
            r = col[ci]
            if r is not None and code in (1, 2):
                rd.add(r)
            if r is not None and code in (0, 2):
                wr.add(r)
        reads.append(frozenset(rd))
        writes.append(frozenset(wr))
    return Listing(list(ics), reads, writes, join_rows(n, blocks, edges))


def join_rows(n: int, blocks: Sequence, edges: Sequence) -> List[bool]:
    """Per row of an ``n``-row ``sassflow@1`` flow, whether what the rows above it left is
    unknown: row 0, and the first row of every block that does not continue the block before
    it through its one ``ft``, ``brft`` or ``sync`` edge (a loop header never does). The "B in
    flight" column (sassmemory.py) reads the same rule. Raises ValueError on a malformed flow."""
    reset = [i == 0 for i in range(n)]
    firsts = []
    for b in blocks:
        f, last = (b.get("first"), b.get("last")) if isinstance(b, dict) else (None, None)
        if not (_int_in(f, 0, max(n, 1) - 1) and _int_in(last, f, n - 1)):
            raise ValueError(f"bad block {b!r}")
        firsts.append((f, bool(b.get("loop_header"))))
    ins: Dict[int, list] = {}
    for e in edges:
        if not isinstance(e, (list, tuple)) or len(e) != 3 \
                or not all(_int_in(x, 0, len(firsts) - 1) for x in e[:2]):
            raise ValueError(f"bad edge {e!r}")
        ins.setdefault(e[1], []).append((e[0], str(e[2])))
    for bid, (f, loop) in enumerate(firsts):
        into = ins.get(bid, [])
        carry = (bid > 0 and not loop and len(into) == 1
                 and into[0][0] == bid - 1 and into[0][1] in _CARRY_EDGES)
        if not carry:
            reset[f] = True
    return reset


# port-read flags in the reply (``p``: [reg, port, flags])
F_FLAG, F_HIT, F_HALF, F_WIDE_UNKNOWN, F_EITHER = 1, 2, 4, 8, 16
#: a hit on a bit-109 = 0 row: value from the entry, the file was read anyway. Only a law with
#: reuse.yield_row_hits "value_only" sets it; the shipped law serves the hit
F_READ_ANYWAY = 32
#: read through its positional port (``port_overrides``; the schema gives no reuse bit)
F_POSITIONAL = 64
F_LATE = 128
F_SECOND = 256


@dataclass(slots=True)
class _Row:
    """One row's facts. ``ports``: (port, reg, half, flagged, marks); ``unported``: slots per
    register on ports the schema does not name; ``late``: reads at issue + late_offset;
    ``either``: bc_either consumer; ``split``: IMAD.WIDE as two half-rows."""
    kind: str                        # none | model | outside | unknown
    stall: int = 1
    yld: int = 0
    nib: int = 0
    pred: bool = False
    reads: FrozenSet[int] = frozenset()
    writes: FrozenSet[int] = frozenset()
    ports: Sequence = ()
    unported: Dict[int, int] = field(default_factory=dict)
    either: bool = False
    reason: Optional[str] = None
    variant: Optional[str] = None
    late: FrozenSet[int] = frozenset()
    split: bool = False
    unmeasured: bool = False
    mnemonic: str = ""


def _halves(base: int, pool) -> List[int]:
    """High halves of a wide operand: the following registers in ``pool``, kept only as an
    aligned pair, quad or octet."""
    for width in (8, 4, 2):
        if base % width == 0 and all(base + d in pool for d in range(1, width)):
            return list(range(base + 1, base + width))
    return []


def _port_list(bits: int) -> str:
    return ", ".join(PORT_NAMES[p] for p in range(4) if (bits >> p) & 1)


def _unnamed_reads(prs, others, reads: FrozenSet[int],
                   writes: FrozenSet[int], covered, pool) -> Dict[int, int]:
    """Source slots per register on ports the schema does not name.

    Each operand without a reuse bit is one slot; the destination (first operand, when the
    row writes it) is left out. The schema gives no widths, so each possible high half of a
    positional operand is its own slot, as is any read no operand accounts for. Without
    ``others`` (an older reuse_ports) only the last kind is known."""
    out: Dict[int, int] = {}
    if others is not None:
        mapped_ops = {r.operand for r in prs}
        regops = [(o, reg) for (o, kind, reg) in others
                  if kind == "R" and reg != RZ and o not in mapped_ops]
        if regops:
            first = min([o for o, _reg in regops] +
                        [r.operand for r in prs if r.kind == "R" and r.reg != RZ])
            halves = set()
            for o, reg in regops:
                if reg not in reads or (o == first and reg in writes):
                    continue
                out[reg] = out.get(reg, 0) + 1
                if pool:
                    halves.update(_halves(reg, pool))
            for h in halves:
                out.setdefault(h, 1)
    for reg in reads:
        if reg not in covered and reg not in out:
            out[reg] = 1
    return out


@dataclass(slots=True)
class _PR:
    """A port read after the law's overrides; ``pos``: positional (no reuse bit of its own)."""
    port: int
    operand: int
    kind: str
    reg: int
    pos: bool = False


def _overridden(law: Law, vk: str, prs, others=()):
    """``prs`` with the law's port overrides applied, or the reason the row cannot be read."""
    short = vk.split(".", 1)[1] if "." in vk else vk
    if vk not in law.ov_variants and short not in law.ov_variants:
        return prs                   # no override names this form
    ov = law.overrides
    out = [_PR(ov.get((vk, r.operand), ov.get((short, r.operand), r.port)),
               r.operand, r.kind, r.reg) for r in prs]
    have = {r.operand for r in prs}
    oth = {o: (kind, reg) for (o, kind, reg) in others or ()}
    for (v, o), p in ov.items():
        if v not in (vk, short) or o in have:
            continue
        if o in oth and oth[o][0] == "R":
            out.append(_PR(p, o, "R", oth[o][1], pos=True))
            continue
        return (f"the law puts operand {o} of {short} on port "
                f"{PORT_NAMES[p]} but the schema names no register field "
                f"for it")
    out.sort(key=lambda r: (r.port, r.operand))
    return out


def _control(ic: int) -> Tuple[int, int, int, bool]:
    """(stall, yield, reuse nibble, guarded) from a 128-bit encoding."""
    hi = ic >> 64
    return ((hi >> 41) & 0xF, 1 - ((hi >> 45) & 1), (hi >> 58) & 0xF,
            ((ic >> 12) & 0xF) != 7)


def _row_facts(law: Law, ic: Optional[int], reads: FrozenSet[int],
               writes: FrozenSet[int], ports_of: Callable) -> _Row:
    if ic is None:
        return _Row("unknown", reads=reads, writes=writes,
                    reason="the row has no encoding in this listing")
    stall, yld, nib, pred = _control(ic)
    rp = ports_of(ic)
    vk = rp.variant

    def row(kind: str, **kw) -> _Row:
        return _Row(kind, stall, yld, nib, pred, reads, writes, variant=vk, **kw)
    if vk is None:
        return row("unknown", reason=f"the {law.arch} schema names no form for this "
                                     f"encoding ({rp.reason or 'unrouted'})")
    prs = rp.reads
    others = getattr(rp, "others", None)
    if law.overrides:
        prs = _overridden(law, vk, prs, others)
        if isinstance(prs, str):
            return row("unknown", reason=prs)
    mn = getattr(rp, "mnemonic", None) or ""
    # no mnemonic: root "" (never an opcode name, _opcode_names)
    toks = mn.split(".")
    unm = law.measured is not None and toks[0] not in law.measured
    late = toks[0] in law.late_roots
    if not prs:
        if nib:
            # Reuse bits on a form the schema gives none: which operand and port is unknown.
            return row("unknown", reason=f"{mn or vk}: the {law.arch} schema gives this form "
                                         f"no reuse bit, yet the row sets reuse flags (nibble "
                                         f"{nib:#x}): what they cache is unknown")
        if not reads:
            return row("none")
        if late:
            # MUFU / POPC / I2F read late through no port; measured: never hit, never clear.
            return row("model", late=reads, unmeasured=unm, mnemonic=mn)
        if law.forms == "all":
            # Unnamed ports are not port-free: analyze() times them only where no entry
            # could serve them (_Reuse.refuse_unnamed_hit).
            return row("model", unported=_unnamed_reads((), others, reads, writes, frozenset(),
                                                        _wide_pool(reads, others)),
                       unmeasured=unm, mnemonic=mn)
        return row("outside", reason=f"{vk.split('.', 1)[-1].split('_')[0]}: no operand-collector "
                                     f"port (memory, XU and control forms are outside the "
                                     f"{law.arch} law)")
    if late:
        # A late form the schema gives a port: the law does not say.
        return row("unknown", reason=f"{mn}: a late-read form with a reuse port is not in the "
                                     f"{law.arch} law")
    if nib:
        problem = _flag_problem(law, prs, nib, mn or vk)
        if problem:
            return row("unknown", reason=problem)
    split = law.split_wide and toks[0] == "IMAD" and "WIDE" in toks[1:]
    ports, unported, either = _port_slots(law, prs, others, reads, writes, nib, split)
    return row("model", ports=ports, unported=unported, either=either, split=split,
               unmeasured=unm, mnemonic=mn)


def _flag_problem(law: Law, prs, nib: int, form: str) -> Optional[str]:
    """Why the row's reuse flags cannot be read, or None. A flag caches its port operand's
    read, so the schema must name a file register there; otherwise (hand-edited SASS) what
    the flag caches or clears is unknown."""
    # a set of distinct powers of two sums to their bitwise or
    stray = nib & ~sum({1 << r.port for r in prs})
    if stray:
        return (f"{form}: a reuse flag on port {_port_list(stray)}, which the "
                f"{law.arch} schema maps to no operand of this form: what it caches is "
                f"unknown")
    odd = sum({1 << r.port for r in prs if (nib >> r.port) & 1 and (r.kind != "R" or r.reg == RZ)})
    if odd:
        return (f"{form}: a reuse flag on port {_port_list(odd)}, whose operand is RZ "
                f"or a uniform register: what it caches is not measured")
    return None


def _port_slots(law: Law, prs, others, reads: FrozenSet[int], writes: FrozenSet[int],
                nib: int, split: bool):
    """-> (port reads (port, reg, half, flagged, marks), unported slots, bc_either consumer)
    of a ported form, with the possible high halves of wide operands."""
    bases = {r.reg for r in prs if r.kind == "R" and r.reg != RZ}
    pool = _wide_pool(reads - bases, others)
    ports = []
    halves = set()
    for r in prs:
        reg = r.reg
        if r.kind != "R" or reg == RZ:
            continue                 # a uniform register or RZ: no bank read
        p = r.port
        flagged = bool((nib >> p) & 1)
        mark = F_POSITIONAL if getattr(r, "pos", False) else 0
        ports.append((p, reg, False, flagged, mark))
        if split and p == 2:
            # Both addend halves belong to the low read window. The later pass
            # re-reads only the two 32-bit multiplicands, bypassing reuse.
            ports.append((p, reg + 1, True, flagged, mark))
            halves.add(reg + 1)
        elif pool and not split:     # IMAD.WIDE's A and B are 32-bit
            for h in _halves(reg, pool):
                ports.append((p, h, True, flagged, mark))
                halves.add(h)
    # An unnamed source on a mapped operand's register (HMMA.SP) is one more slot on it.
    unported = _unnamed_reads(prs, others, reads, writes, bases | halves, pool)
    return ports, unported, law.bc_either and not {1, 2} <= {r.port for r in prs}


def _wide_pool(reads: FrozenSet[int], others) -> Optional[FrozenSet[int]]:
    """High-half candidates: reads no operand names as its own register. Without ``others``
    (an older reuse_ports) a leftover read cannot be told from a wide half: None."""
    if others is None:
        return None
    return reads - {reg for (_o, kind, reg) in others if kind == "R"}


@dataclass(frozen=True)
class _Entry:
    reg: int
    row: int          # the flagged row that set it
    stale: int = -1   # the row that wrote ``reg`` after the flag (-1: none)


class _Reuse:
    """Entries per (port, bank): MUST (certainly live, hits counted) and MAY (possibly live,
    hazards reported)."""

    def __init__(self, law: Law):
        self.law = law
        self.must: Dict[Tuple[int, int], _Entry] = {}
        self.may: Dict[Tuple[int, int], Dict[int, _Entry]] = {}

    def clear(self, may: bool = True):
        """Drop the MUST entries, and the MAY ones unless ``may`` is False (an entry that may
        still be live)."""
        self.must.clear()
        if may:
            self.may.clear()

    def _bank(self, reg: int) -> int:
        return reg % self.law.nbanks

    def lookup(self, row: _Row, p: int, reg: int):
        """-> (must entry or None, via_other_port, may entries of reg)."""
        b = self._bank(reg)
        ports = (p, 3 - p) if (row.either and p in (1, 2)) else (p,)
        hit = None
        via = False
        for q in ports:
            e = self.must.get((q, b))
            if e is not None and e.reg == reg:
                hit, via = e, q != p
                break
        maybe = [self.may[(q, b)][reg] for q in ports if reg in self.may.get((q, b), ())]
        return hit, via, maybe

    def refuse_unnamed_hit(self, row: _Row) -> None:
        """Fail closed: an unported read an entry may serve makes the row unknown (its cost
        would depend on a port the schema does not name)."""
        law = self.law
        for reg in sorted(row.unported):
            b = reg % law.nbanks
            for q in range(4):
                e = self.must.get((q, b))
                if (e is not None and e.reg == reg) or reg in (self.may.get((q, b)) or ()):
                    bank = ("even", "odd")[b] if law.nbanks == 2 else f"bank {b}"
                    row.kind = "unknown"
                    row.reason = (
                        f"{row.mnemonic or row.variant}: the {law.arch} schema "
                        f"names no reuse port for R{reg}, and the "
                        f"({PORT_NAMES[q]}, {bank}) entry may hold "
                        f"R{reg}: whether the read hits depends on that port")
                    return

    def clear_bank_keys(self, reg: int):
        for q in range(4):
            self.must.pop((q, self._bank(reg)), None)

    def add_may(self, key, e: _Entry, keep: bool):
        d = dict(self.may.get(key) or {}) if keep else {}
        d[e.reg] = e
        self.may[key] = d

    def cached(self, key, other, reg: int, i: int):
        """-> (MUST, MAY) entry a flagged read of ``reg`` leaves at ``key``. A hit keeps the
        value it hit, stale or not (bank_sim.replay_values); a miss caches the file's value."""
        old = self.must.get(key)
        stale = old.stale if (old is not None and old.reg == reg) else -1
        must = _Entry(reg, i, stale)
        if stale < 0:
            for k in (key, other):
                e = (self.may.get(k) or {}).get(reg) if k is not None else None
                if e is not None and e.stale >= 0:
                    return must, _Entry(reg, i, e.stale)
        return must, must

    def apply_reads(self, i: int, row: _Row):
        law = self.law
        for p, reg, half, flagged, mark in sorted(row.ports):
            key = (p, self._bank(reg))
            other = (3 - p, key[1]) if (row.either and p in (1, 2)) else None
            if (mark & F_POSITIONAL and flagged) or (half and law.wide_reuse != "each_half"):
                # Whether a flag on a positional port caches anything, and what a flagged
                # wide operand caches, are unmeasured: MUST drops the key, MAY keeps it for
                # the hazard check.
                if flagged:
                    self.add_may(key, self.cached(key, None, reg, i)[1], keep=True)
                self.must.pop(key, None)
                continue
            if other is not None:
                # Served from B or C: which entry survives is not measured.
                self.must.pop(other, None)
            if flagged:
                m, y = self.cached(key, other, reg, i)
                # a guarded row may not run: its entry is certain only if it was already there
                old = self.must.get(key)
                if not row.pred or (old is not None and old.reg == reg):
                    self.must[key] = m
                else:
                    self.must.pop(key, None)
                self.add_may(key, y, keep=row.pred)
                # A flag sets the key of its operand's port, also for a bc_either
                # consumer: ptxas relies on it (LEA.HI.X R24.reuse, IMAD.X ..., LEA.HI.X).
            elif law.clear_unflagged:
                # An unflagged read clears its key, for bc_either too.
                self.must.pop(key, None)
                if not row.pred:
                    self.may.pop(key, None)
        for reg in row.unported:
            # An unnamed-port read may use any port and clear that key in its bank.
            self.clear_bank_keys(reg)

    def apply_unknown(self, i: int, row: _Row):
        for reg in row.reads:
            self.clear_bank_keys(reg)
            if row.nib:
                for q in range(4):
                    key = (q, self._bank(reg))
                    e = (self.may.get(key) or {}).get(reg)
                    self.add_may(key, _Entry(reg, i, e.stale if e is not None else -1),
                                 keep=True)
        for q in range(4):
            if (row.nib >> q) & 1:
                # A flag on an unknown read: no entry of that port is certain afterwards.
                for b in range(self.law.nbanks):
                    self.must.pop((q, b), None)

    def apply_writes(self, i: int, row: _Row):
        if not row.writes:
            return
        inval = self.law.write_invalidates
        for key, e in list(self.must.items()):
            if e.reg in row.writes and not row.pred:
                if inval:
                    del self.must[key]
                elif e.stale < 0:
                    self.must[key] = _Entry(e.reg, e.row, i)
        for key, d in list(self.may.items()):
            if not row.writes.isdisjoint(d):
                nd = self.may[key] = dict(d)
                for reg, e in d.items():
                    if reg in row.writes and inval and not row.pred:
                        del nd[reg]
                    elif reg in row.writes and not inval and e.stale < 0:
                        nd[reg] = _Entry(e.reg, e.row, i)


def _bank_reads(slots: Dict[int, int], nb: int, merge3: bool, late3: bool = False):
    """Reads per bank of one (half-)row, banks where a register is named twice, and late reads
    per bank. One read per register; with ``merge3`` three or more slots cost two, with
    ``late3`` they are one read taken late."""
    rd = [0] * nb
    rep = [False] * nb
    late = [0] * nb
    for reg, k in slots.items():
        b = reg % nb
        if k > 1:
            rep[b] = True
        if late3 and k >= 3:
            late[b] += 1
        else:
            rd[b] += 2 if (merge3 and k >= 3) else 1
    return rd, rep, late


K_NONE, K_MODEL, K_OUTSIDE, K_UNKNOWN = 0, 1, 2, 3
#: row flags: guarded
R_PRED = 1
#: the law's estimate (``overlap.split_flagged``)
R_ESTIMATE = 2
#: a form outside ``reads.measured`` given a stall or wait (B300: HMMA's ten reads)
R_UNMEASURED = 4
NO_PORT = -1


def analyze(law: Law, listing: Listing, ports_of: Callable,
            hit_rows: bool = False, head: Optional[int] = None, items: bool = False) -> dict:
    """The ``sass_banks@1`` reply for one listing (columnar, docs/BANK_MODEL.md;
    :func:`row_view` reads one row). ``ports_of`` comes from :func:`schema_ports`.

    ``hit_rows`` adds ``hset``: per ``ops`` read, the row whose flag set the entry hit
    (pipebank.py reads it), and ``held_at``/``held``/``entries``: the reuse entries the model is
    certain of before each row's reads (the pipeline view's reuse cache draws them). ``head``
    marks the listing as a prefix cut at ``head`` rows and reports ``head_cut``: ``live_min``
    and the ``edge`` rows that ran off the cut. ``items`` adds ``prefetch`` under prefetch1:
    the timing input per item (row, reads with reuse, early cycle, late reads, gap in ticks),
    the rows that start a region, ``early`` and ``late_offset``, for a walk that places the
    reads itself (pipewalk._Prefetch).
    The reply stays columnar. The operand timing walk retains bounded normalized
    states and reuses equivalent transitions for marginal-cost replays."""
    cols, reuse = _walk_rows(law, listing, ports_of, hit_rows)
    edge_rows: List[int] = []
    tm = _time_regions(law, cols, head, edge_rows)
    cy = bank_timing.cycles
    out = {
        "schema": SCHEMA,
        "arch": law.arch,
        "law": law.summary(),
        "n": cols.n,
        "banks": cols.nb,
        "kind": cols.kind,
        "why": cols.why,
        "flags": cols.flags,
        "reads": cols.reads,
        "at": cols.at,
        "ops": cols.ops,
        "conf": [x for pair in zip(cols.x1, cols.x0) for x in pair],
        "stall": tm.stall,
        "free": tm.free,
        "wait": tm.wait,
        "pf": tm.pfc,
        "gap": [cy(t) for t in cols.gt],
        "reasons": list(cols.reasons),
        "hazards": cols.hazards,
        "totals": {
            # stall over the conflict-free run, row-cost sum, and issue-to-issue time
            # (with reuse, without, conflict-free); straight-line, loops once
            "stall": [cy(tm.over[0]), cy(tm.over[1])],
            "row_sum": [cy(tm.sum_cost[0]), cy(tm.sum_cost[1])],
            "time": [cy(tm.span[0]), cy(tm.span[1]), cy(tm.span[2])],
            "rows": cols.counts,
            "hazards": len(cols.hazards),
            "prefetch": {"rows": tm.pf_sum[0], "cy": cy(tm.pf_sum[1])},
            "unsettled": tm.unsettled,
        },
    }
    if hit_rows:
        out["hset"] = cols.hset
        out["held_at"], out["held"], out["entries"] = cols.held_at, cols.held, cols.entries
    if items and cols.items is not None:
        it = cols.items
        out["prefetch"] = {"row": it.row, "r": it.r1, "e": it.e1, "late": it.l1, "gap": it.gap,
                           "start": [j for j in range(cols.n) if j == 0 or cols.region_break[j]],
                           "early": law.early, "late_offset": law.late_offset}
        if law.operand_lookahead:
            out["prefetch"].update(operand_lookahead=law.operand_lookahead,
                                   operands=it.operands1, positioned=it.positioned)
    if head is not None:
        live = [e.row for e in reuse.must.values()] + \
            [e.row for d in reuse.may.values() for e in d.values()]
        out["head_cut"] = {"live_min": min(live, default=None),
                           "edge": sorted(set(edge_rows))}
    return out


class _Columns:
    """What the row walk gives the timing pass, one flat column per fact (no per-row objects).

    Per row: ``kind``, ``why`` (reason index), ``flags``, ``unm`` (a form outside
    reads.measured), ``reads`` (nb with reuse, nb without), ``at`` (first ``ops`` triple),
    ``x1``/``x0`` (conflict cycles with/without reuse), ``gt`` (the issue gap, ticks),
    ``region_break``. The queue rule reads ``q1``/``q0`` (reads per bank); prefetch1 reads
    ``items`` (one per row, two for an IMAD.WIDE split). With ``hit_rows``, ``hset`` gives
    per op the row that set the entry it hit, and ``held_at``/``held`` the MUST entries in force
    before each row's reads, as ids into ``entries`` ([port, reg, set row, rewritten at] each)."""

    def __init__(self, n: int, nb: int, prefetch: bool, hit_rows: bool):
        self.n, self.nb, self.hit_rows = n, nb, hit_rows
        self.kind = [K_NONE] * n
        self.why = [-1] * n
        self.flags = [0] * n
        self.unm = [False] * n
        self.reads = [0] * (2 * nb * n)
        self.at = [0] * (n + 1)
        self.ops: List[int] = []         # [reg, port, flags] per operand read
        self.hset: List[int] = []
        self.q1 = [0] * (nb * n)
        self.q0 = [0] * (nb * n)
        self.x1 = [0] * n
        self.x0 = [0] * n
        self.gt = [0] * n
        self.region_break = [False] * n
        self.counts = {"modelled": 0, "outside": 0, "unknown": 0, "none": 0}
        self.hazards: List[dict] = []
        self.reasons: Dict[str, int] = {}      # reason text -> index, in first-seen order
        self.items = _Items() if prefetch else None
        self.held_at = [0] * (n + 1) if hit_rows else None
        self.held: List[int] = []
        self.entries: List[int] = []
        self._eid: Dict[tuple, int] = {}     # (port, entry) -> its id in ``entries``

    def reason(self, txt: str) -> int:
        return self.reasons.setdefault(txt, len(self.reasons))

    def op(self, reg: int, port: int, fl: int, set_by: int = -1) -> None:
        self.ops.extend((reg, port, fl))
        if self.hit_rows:
            self.hset.append(set_by)

    def hold(self, i: int, must: Dict[Tuple[int, int], "_Entry"]) -> None:
        """Row ``i``'s MUST entries before its reads; an entry kept across rows keeps its id."""
        self.held_at[i] = len(self.held)
        for (p, _b), e in sorted(must.items()):
            k = self._eid.get((p, e))
            if k is None:
                k = self._eid[(p, e)] = len(self.entries) // 4
                self.entries.extend((p, e.reg, e.row, e.stale))
            self.held.append(k)


@dataclass
class _Items:
    """prefetch1 items, flat: per item its row and gap (ticks); per item and bank the reads
    with reuse (r1) and without (r0), the early cycle allowed (e1, e0) and late reads (l1, l0)."""
    row: List[int] = field(default_factory=list)
    r1: List[int] = field(default_factory=list)
    r0: List[int] = field(default_factory=list)
    e1: List[int] = field(default_factory=list)
    e0: List[int] = field(default_factory=list)
    l1: List[int] = field(default_factory=list)
    l0: List[int] = field(default_factory=list)
    gap: List[int] = field(default_factory=list)
    operands1: list = field(default_factory=list)
    operands0: list = field(default_factory=list)
    positioned: list = field(default_factory=list)
    positioned0: list = field(default_factory=list)

    def add(self, i: int, r1, r0, e1, e0, l1, l0, g: int) -> None:
        self.row.append(i)
        self.r1.extend(r1)
        self.r0.extend(r0)
        self.e1.extend(e1)
        self.e0.extend(e0)
        self.l1.extend(l1)
        self.l0.extend(l0)
        self.gap.append(g)
        self.operands1.append([])
        self.operands0.append([])
        self.positioned.append(False)
        self.positioned0.append(False)

    def add_idle(self, i: int, nb: int, g: int) -> None:
        zero = [0] * nb
        self.add(i, zero, zero, zero, zero, zero, zero, g)
        self.positioned[-1] = True
        self.positioned0[-1] = True


def _walk_rows_py(law: Law, listing: Listing, ports_of: Callable, hit_rows: bool):
    """Phase 1: every row's facts through the reuse entries, in flow order. -> (columns,
    the entries left at the end)."""
    n = len(listing.ics)
    nb = law.nbanks
    cols = _Columns(n, nb, law.rule == "prefetch1", hit_rows)
    items = cols.items
    reuse = _Reuse(law)
    floor = (bank_timing.ticks(law.floor[0]), bank_timing.ticks(law.floor[1]))
    ics = listing.ics
    yield_row = None             # the last row yielded: clear before this row (-2: unknown)
    for i in range(n):
        row = _row_facts(law, ics[i], listing.reads[i], listing.writes[i], ports_of)
        cols.at[i] = len(cols.ops) // 3
        if yield_row is not None:
            # After a yield row, its own flags included (REGISTER_BANKS.md Q2; ptxas never
            # flags a yield row). -2: no encoding, yield unknown, so MUST clears but every
            # entry may still be live.
            reuse.clear(may=yield_row != -2)
            yield_row = None
        if listing.reset[i]:
            # What the rows before a join left is unknown. A stale entry live at a region's
            # end is not a hazard: its reader starts from nothing in another block.
            reuse.clear()
            cols.region_break[i] = True
        if cols.held_at is not None:
            cols.hold(i, reuse.must)
        if law.yield_clears and (ics[i] is None or row.yld == 1):
            # A yield row clears the entries after its own lookups (the clear above).
            yield_row = i if ics[i] is not None else -2
        if row.kind == "model" and row.unported:
            reuse.refuse_unnamed_hit(row)
        cols.counts["modelled" if row.kind == "model" else row.kind] += 1
        if row.kind == "unknown":
            reuse.apply_unknown(i, row)
            reuse.apply_writes(i, row)
            cols.kind[i] = K_UNKNOWN
            cols.why[i] = cols.reason(row.reason or "unknown")
            cols.region_break[i] = True
            if i + 1 < n:
                cols.region_break[i + 1] = True
            continue
        # Stall >= 2 is the gap; at 0 and 1 the law's floor by raw bit 109.
        g = cols.gt[i] = row.stall * bank_timing.UNIT if row.stall >= 2 else floor[1 - row.yld]
        if row.pred:
            cols.flags[i] = R_PRED
        if row.kind != "model":
            _portless_row(cols, reuse, i, row, nb)
            if items is not None:
                items.add_idle(i, nb, g)
                items.positioned[-1] = not row.reads
                items.positioned0[-1] = not row.reads
            continue
        if row.reads or row.ports or row.late:
            _model_row(law, cols, reuse, i, row, g)
        elif items is not None:
            items.add_idle(i, nb, g)     # a ported form reading only RZ / URs
        reuse.apply_reads(i, row)
        reuse.apply_writes(i, row)
    cols.at[n] = len(cols.ops) // 3
    if cols.held_at is not None:
        cols.held_at[n] = len(cols.held)
    return cols, reuse


class _ReuseLiveProxy:
    """Minimal reuse view carrying end-of-walk live row numbers for ``analyze(head=...)``."""
    __slots__ = ("must", "may")

    def __init__(self, live_rows: List[int]):
        self.must = {k: _Entry(0, r) for k, r in enumerate(live_rows)}
        self.may = {}


_KIND_CODE = {"none": K_NONE, "model": K_MODEL, "outside": K_OUTSIDE, "unknown": K_UNKNOWN}
_ROW_IN_FMT = "<BB2xIIIBBBBIIIIIIIIIIB3xii"
_PORT_IN_FMT = "<IIBB2xI"


def _walk_rows_native(law: Law, listing: Listing, ports_of: Callable, hit_rows: bool):
    lib = _kscope_native.library()
    n = len(listing.ics)
    nb = law.nbanks
    prefetch = law.rule == "prefetch1"
    floor0 = bank_timing.ticks(law.floor[0])
    floor1 = bank_timing.ticks(law.floor[1])

    rp_cache: Dict[int, object] = {}

    def cached_ports(ic: int):
        got = rp_cache.get(ic)
        if got is None:
            got = ports_of(ic)
            rp_cache[ic] = got
        return got

    pre_reasons: List[str] = []
    pre_reason_idx: Dict[str, int] = {}
    forms: List[str] = []
    form_idx: Dict[str, int] = {}

    def intern_reason(txt: str) -> int:
        idx = pre_reason_idx.get(txt)
        if idx is None:
            idx = len(pre_reasons)
            pre_reasons.append(txt)
            pre_reason_idx[txt] = idx
        return idx

    def intern_form(txt: str) -> int:
        idx = form_idx.get(txt)
        if idx is None:
            idx = len(forms)
            forms.append(txt)
            form_idx[txt] = idx
        return idx

    rows_buf = bytearray(n * 72)
    ports_chunks: List[bytes] = []
    n_ports_total = 0
    unp_regs = array.array("I")
    unp_cnts = array.array("I")
    late_regs = array.array("I")
    reads_regs = array.array("I")
    writes_regs = array.array("I")

    ics = listing.ics
    l_reads = listing.reads
    l_writes = listing.writes
    l_reset = listing.reset
    pack_row = struct.Struct(_ROW_IN_FMT).pack_into
    pack_port = struct.Struct(_PORT_IN_FMT).pack

    for i in range(n):
        ic = ics[i]
        rds = l_reads[i]
        wrs = l_writes[i]
        row = _row_facts(law, ic, rds, wrs, cached_ports)
        ports_off = n_ports_total
        ports_len = len(row.ports)
        if ports_len:
            for p, reg, half, flagged, mark in row.ports:
                ports_chunks.append(pack_port(p, reg, 1 if half else 0, 1 if flagged else 0, mark))
            n_ports_total += ports_len
        unp_off = len(unp_regs)
        unp_len = len(row.unported)
        if unp_len:
            for reg, k in row.unported.items():
                unp_regs.append(reg)
                unp_cnts.append(k)
        late_off = len(late_regs)
        late_len = len(row.late)
        if late_len:
            late_regs.extend(row.late)
        reads_off = len(reads_regs)
        reads_len = len(rds)
        if reads_len:
            reads_regs.extend(rds)
        writes_off = len(writes_regs)
        writes_len = len(wrs)
        if writes_len:
            writes_regs.extend(wrs)

        kcode = _KIND_CODE[row.kind]
        rid = -1
        if kcode in (K_UNKNOWN, K_OUTSIDE):
            rid = intern_reason(row.reason or row.kind)
        fid = -1
        if unp_len:
            fid = intern_form(row.mnemonic or row.variant or "")

        pack_row(
            rows_buf, i * 72,
            1 if ic is not None else 0,
            kcode,
            row.stall, row.yld, row.nib,
            1 if row.pred else 0,
            1 if row.split else 0,
            1 if row.unmeasured else 0,
            1 if row.either else 0,
            ports_off, ports_len,
            unp_off, unp_len,
            late_off, late_len,
            reads_off, reads_len,
            writes_off, writes_len,
            1 if l_reset[i] else 0,
            rid, fid,
        )

    flags_bits = (
        (1 << 0 if law.yield_clears else 0)
        | (1 << 1 if law.yield_hits_read else 0)
        | (1 << 2 if law.wide_reuse == "each_half" else 0)
        | (1 << 3 if law.bc_either else 0)
        | (1 << 4 if law.clear_unflagged else 0)
        | (1 << 5 if law.write_invalidates else 0)
        | (1 << 6 if law.merge3 else 0)
        | (1 << 7 if law.late3 else 0)
        | (1 << 8 if prefetch else 0)
        | (1 << 9 if hit_rows else 0)
    )

    rows_c = (_kscope_native.CKsWalkRowIn * n).from_buffer(rows_buf) if n else ctypes.POINTER(_kscope_native.CKsWalkRowIn)()
    ports_bytes = b"".join(ports_chunks)
    ports_c = (_kscope_native.CKsWalkPortIn * n_ports_total).from_buffer_copy(ports_bytes) if n_ports_total else ctypes.POINTER(_kscope_native.CKsWalkPortIn)()

    def u32p(arr):
        return (ctypes.c_uint32 * len(arr)).from_buffer(arr) if arr else ctypes.POINTER(ctypes.c_uint32)()

    h = _kscope_native.Handle(lib.ks_bank_walk_free)
    try:
        lib.ks_bank_walk_rows(
            rows_c, n,
            ports_c, n_ports_total,
            u32p(unp_regs), u32p(unp_cnts), len(unp_regs),
            u32p(late_regs), len(late_regs),
            u32p(reads_regs), len(reads_regs),
            u32p(writes_regs), len(writes_regs),
            nb, bank_timing.UNIT, law.early, floor0, floor1, flags_bits,
            h.ref,
        )
        if not h.ptr:
            raise RuntimeError("libtracedec: ks_bank_walk_rows returned no handle")
        s = lib.ks_bank_walk_summary(h.ptr).contents
        if s.status != 0:
            raise RuntimeError(f"libtracedec: ks_bank_walk_rows failed (status {s.status})")

        cols = _Columns(n, nb, prefetch, hit_rows)
        cols.counts = {
            "modelled": int(s.counts[0]),
            "outside": int(s.counts[1]),
            "unknown": int(s.counts[2]),
            "none": int(s.counts[3]),
        }
        if n:
            cols.kind = list(ctypes.string_at(s.kind_ptr, n))
            raw_why = list(struct.unpack(f"<{n}i", ctypes.string_at(s.why_ptr, n * 4)))
            refuses = list(struct.iter_unpack(
                "<IIIIi", ctypes.string_at(s.refuse_reasons_ptr, s.refuse_reasons_len * 20)
            )) if s.refuse_reasons_len else []
            for i, w in enumerate(raw_why):
                if w == -1:
                    continue
                if w >= 0:
                    cols.why[i] = cols.reason(pre_reasons[w])
                else:
                    _rrow, rreg, rport, rbank, rfid = refuses[-w - 2]
                    bank_name = ("even", "odd")[rbank] if nb == 2 else f"bank {rbank}"
                    txt = (
                        f"{forms[rfid]}: the {law.arch} schema names no reuse port for R{rreg}, "
                        f"and the ({PORT_NAMES[rport]}, {bank_name}) entry may hold R{rreg}: "
                        f"whether the read hits depends on that port"
                    )
                    cols.why[i] = cols.reason(txt)

            cols.flags = list(struct.unpack(f"<{n}I", ctypes.string_at(s.flags_ptr, n * 4)))
            cols.unm = [bool(b) for b in ctypes.string_at(s.unm_ptr, n)]
            cols.reads = list(struct.unpack(f"<{2 * nb * n}q", ctypes.string_at(s.reads_ptr, 2 * nb * n * 8)))
            cols.at = list(struct.unpack(f"<{n + 1}I", ctypes.string_at(s.at_ptr, (n + 1) * 4)))
            cols.x1 = list(struct.unpack(f"<{n}q", ctypes.string_at(s.x1_ptr, n * 8)))
            cols.x0 = list(struct.unpack(f"<{n}q", ctypes.string_at(s.x0_ptr, n * 8)))
            cols.gt = list(struct.unpack(f"<{n}q", ctypes.string_at(s.gt_ptr, n * 8)))
            cols.region_break = [bool(b) for b in ctypes.string_at(s.region_break_ptr, n)]
            if not prefetch:
                cols.q1 = list(struct.unpack(f"<{nb * n}q", ctypes.string_at(s.q1_ptr, nb * n * 8)))
                cols.q0 = list(struct.unpack(f"<{nb * n}q", ctypes.string_at(s.q0_ptr, nb * n * 8)))

        if s.ops_len:
            cols.ops = list(struct.unpack(f"<{s.ops_len}i", ctypes.string_at(s.ops_ptr, s.ops_len * 4)))
            if hit_rows:
                cols.hset = list(struct.unpack(f"<{s.ops_len // 3}i", ctypes.string_at(s.hset_ptr, (s.ops_len // 3) * 4)))
        if hit_rows:
            cols.held_at = list(struct.unpack(f"<{n + 1}I", ctypes.string_at(s.held_at_ptr, (n + 1) * 4)))
            if s.held_len:
                cols.held = list(struct.unpack(f"<{s.held_len}I", ctypes.string_at(s.held_ptr, s.held_len * 4)))
            if s.entries_len:
                cols.entries = list(struct.unpack(f"<{s.entries_len}i", ctypes.string_at(s.entries_ptr, s.entries_len * 4)))

        if s.hazards_len:
            cols.hazards = [
                {
                    "kind": "maybe" if is_maybe else "stale",
                    "row": row,
                    "reg": reg,
                    "port": port,
                    "set_at": set_at,
                    "written_at": written_at,
                }
                for is_maybe, row, reg, port, set_at, written_at in struct.iter_unpack(
                    "<B3xIIIii", ctypes.string_at(s.hazards_ptr, s.hazards_len * 24)
                )
            ]

        if prefetch and s.n_items:
            ni = s.n_items
            it = cols.items
            it.row = list(struct.unpack(f"<{ni}I", ctypes.string_at(s.item_row_ptr, ni * 4)))
            it.r1 = list(struct.unpack(f"<{ni * nb}q", ctypes.string_at(s.item_r1_ptr, ni * nb * 8)))
            it.r0 = list(struct.unpack(f"<{ni * nb}q", ctypes.string_at(s.item_r0_ptr, ni * nb * 8)))
            it.e1 = list(ctypes.string_at(s.item_e1_ptr, ni * nb))
            it.e0 = list(ctypes.string_at(s.item_e0_ptr, ni * nb))
            it.l1 = list(struct.unpack(f"<{ni * nb}q", ctypes.string_at(s.item_l1_ptr, ni * nb * 8)))
            it.l0 = list(struct.unpack(f"<{ni * nb}q", ctypes.string_at(s.item_l0_ptr, ni * nb * 8)))
            it.gap = list(struct.unpack(f"<{ni}q", ctypes.string_at(s.item_gap_ptr, ni * 8)))
            it.positioned = [bool(b) for b in ctypes.string_at(s.item_positioned_ptr, ni)]
            it.positioned0 = [bool(b) for b in ctypes.string_at(s.item_positioned0_ptr, ni)]
            o1_offs = struct.unpack(f"<{ni + 1}I", ctypes.string_at(s.item_ops1_off_ptr, (ni + 1) * 4))
            o0_offs = struct.unpack(f"<{ni + 1}I", ctypes.string_at(s.item_ops0_off_ptr, (ni + 1) * 4))
            o1_flat = [list(t) for t in struct.iter_unpack(
                "<iii", ctypes.string_at(s.item_ops1_ptr, s.item_ops1_len * 4)
            )] if s.item_ops1_len else []
            o0_flat = [list(t) for t in struct.iter_unpack(
                "<iii", ctypes.string_at(s.item_ops0_ptr, s.item_ops0_len * 4)
            )] if s.item_ops0_len else []
            it.operands1 = [o1_flat[o1_offs[k] // 3:o1_offs[k + 1] // 3] for k in range(ni)]
            it.operands0 = [o0_flat[o0_offs[k] // 3:o0_offs[k + 1] // 3] for k in range(ni)]

        live_rows = list(struct.unpack(
            f"<{s.live_rows_len}I", ctypes.string_at(s.live_rows_ptr, s.live_rows_len * 4)
        )) if s.live_rows_len else []
        return cols, _ReuseLiveProxy(live_rows)
    finally:
        h.free()


def _diff_walk_rows(py_res, nat_res) -> Optional[str]:
    pc, pr = py_res
    nc, nr = nat_res
    for attr in ("n", "nb", "kind", "why", "flags", "unm", "reads", "at", "ops", "hset",
                 "q1", "q0", "x1", "x0", "gt", "region_break", "counts", "hazards", "reasons",
                 "held_at", "held", "entries"):
        if getattr(pc, attr) != getattr(nc, attr):
            return f"cols.{attr} differs"
    if (pc.items is None) != (nc.items is None):
        return "cols.items presence differs"
    if pc.items is not None:
        for attr in ("row", "r1", "r0", "e1", "e0", "l1", "l0", "gap",
                     "operands1", "operands0", "positioned", "positioned0"):
            if getattr(pc.items, attr) != getattr(nc.items, attr):
                return f"cols.items.{attr} differs"
    plive = min([e.row for e in pr.must.values()] + [e.row for d in pr.may.values() for e in d.values()], default=None)
    nlive = min([e.row for e in nr.must.values()], default=None)
    if plive != nlive:
        return f"live_min differs: py={plive} vs nat={nlive}"
    return None


def _walk_rows(law: Law, listing: Listing, ports_of: Callable, hit_rows: bool):
    """Phase 1: every row's facts through the reuse entries, in flow order. -> (columns,
    the entries left at the end)."""
    if _Reuse.apply_reads is not _ORIG_APPLY_READS:
        return _walk_rows_py(law, listing, ports_of, hit_rows)
    return _kscope_native.run(
        "bankmodel._walk_rows",
        lambda: _walk_rows_py(law, listing, ports_of, hit_rows),
        lambda: _walk_rows_native(law, listing, ports_of, hit_rows),
        _diff_walk_rows,
    )


_ORIG_APPLY_READS = _Reuse.apply_reads


def _portless_row(cols: _Columns, reuse: "_Reuse", i: int, row: _Row, nb: int) -> None:
    """A row the law does not time: no reads, or a form outside the law. It reads no port, so
    the walk skips apply_reads for it."""
    if row.kind == "outside":
        cols.kind[i] = K_OUTSIDE
        cols.why[i] = cols.reason(row.reason or "outside")
    o = 2 * nb * i
    for reg in row.reads:
        # An outside form may clear any port's key in its banks.
        reuse.clear_bank_keys(reg)
        cols.reads[o + reg % nb] += 1
        cols.reads[o + nb + reg % nb] += 1
    reuse.apply_writes(i, row)


@dataclass
class _Slots:
    """One modelled row's source slots per register that reach the register file, with reuse
    (``s1``) and without (``s0``), and the banks where a hit saved a read (``hb``). An
    IMAD.WIDE's later multiplicand reads bypass these reuse lookups."""
    s1: Counter = field(default_factory=Counter)
    s0: Counter = field(default_factory=Counter)
    hb: set = field(default_factory=set)
    addend1: List[int] = field(default_factory=list)
    addend0: List[int] = field(default_factory=list)


def _model_row(law: Law, cols: _Columns, reuse: "_Reuse", i: int, row: _Row, g: int) -> None:
    sl = _port_reads(law, cols, reuse, i, row)
    for reg, k in sorted(row.unported.items()):
        sl.s0[reg] += k
        sl.s1[reg] += k
        for _ in range(k):
            cols.op(reg, NO_PORT, 0)
    lt = [0] * law.nbanks
    for reg in sorted(row.late):
        lt[reg % law.nbanks] += 1
        cols.op(reg, NO_PORT, F_LATE)
    _bank_load(law, cols, i, row, sl, lt, g)
    if row.split and row.nib:
        # a flagged split row (the law's estimate): _flag_problem left no flag off a port read
        cols.flags[i] |= R_ESTIMATE
    cols.kind[i] = K_MODEL
    cols.unm[i] = row.unmeasured


def _port_reads(law: Law, cols: _Columns, reuse: "_Reuse", i: int, row: _Row) -> _Slots:
    """Look every port read up in the entries as they stand before this row's reads: flags,
    hits and hazards go to ``ops``/``hazards``; slots that reach the file are counted.
    An IMAD.WIDE's control belongs to its second half-row, so the first half is served as
    usual."""
    yv = law.yield_hits_read and row.yld == 1
    nb = law.nbanks
    sl = _Slots()
    hz_here: List[dict] = []
    for p, reg, half, flagged, mark in row.ports:
        fl = mark | (F_FLAG if flagged else 0) | (F_HALF if half else 0)
        hit, via, maybe = reuse.lookup(row, p, reg)
        if half and law.wide_reuse != "each_half":
            fl |= F_WIDE_UNKNOWN
            hit = None
        yr = yv if mark & F_SECOND else (yv and not row.split)
        if hit is not None:
            fl |= F_HIT | (F_EITHER if via else 0) | (F_READ_ANYWAY if yr else 0)
        # a stale hit, else the first stale MAY entry (once per register and port)
        hz = ("stale", hit) if hit is not None and hit.stale >= 0 else None
        if hz is None and maybe and not any(h["reg"] == reg and h["port"] == p for h in hz_here):
            hz = next((("maybe", e) for e in maybe if e.stale >= 0), None)
        if hz is not None:
            hz_here.append({"kind": hz[0], "row": i, "reg": reg, "port": p,
                            "set_at": hz[1].row, "written_at": hz[1].stale})
        served = hit is not None and not yr
        if row.split and half:
            # A wide operand's other register is a separate transaction even
            # when it aliases a 32-bit multiplicand (q5_wide_o2 on the B300).
            sl.addend0.append(reg)
            if served:
                sl.hb.add(reg % nb)
            else:
                sl.addend1.append(reg)
        elif reg in row.reads:
            sl.s0[reg] += 1
            if served:
                sl.hb.add(reg % nb)
            else:
                sl.s1[reg] += 1
        cols.op(reg, p, fl, hit.row if hit is not None else -1)
    if row.split:
        # These are physical reads even for A = B or a reuse hit in the low
        # pass. Keep them out of row.ports, so they never clear or fill reuse.
        for p, reg, half, _flagged, _mark in row.ports:
            if p in (0, 1) and not half and reg in row.reads:
                cols.op(reg, p, F_SECOND)
    cols.hazards.extend(hz_here)
    return sl


def _bank_load(law: Law, cols: _Columns, i: int, row: _Row, sl: _Slots, lt: List[int],
               g: int) -> None:
    """Reads per bank, conflict cycles and the timing input (queue counts or prefetch items)
    of one modelled row, with reuse and without."""
    nb = law.nbanks
    r1, rep1, l1 = _bank_reads(sl.s1, nb, law.merge3, law.late3)
    r0, rep0, l0 = _bank_reads(sl.s0, nb, law.merge3, law.late3)
    for reg in sl.addend1:
        r1[reg % nb] += 1
    for reg in sl.addend0:
        r0[reg % nb] += 1
    # A hit that serves one of a register's three slots leaves two that reach the file, read
    # once at the usual cycle as two slots are. No cell measured a hit on a three-slot register
    lt1 = [lt[b] + l1[b] for b in range(nb)]
    lt0 = [lt[b] + l0[b] for b in range(nb)]
    # The model gives a bank one late read cycle, so a second late read there (HMMA.SP naming
    # R28..R31 in three slots: R28 and R30) is read in the row's window like any other. No cell
    # has two three-slot registers in one bank
    for r, lts in ((r1, lt1), (r0, lt0)):
        for b in range(nb):
            if lts[b] > 1:
                r[b] += lts[b] - 1
                lts[b] = 1
    q1 = [r1[b] + lt1[b] for b in range(nb)]
    q0 = [r0[b] + lt0[b] for b in range(nb)]
    o = 2 * nb * i
    cols.reads[o:o + 2 * nb] = q1 + q0
    # A split row has two cycles for its low-pass reads. Its later A/B
    # re-reads can delay another row, but never conflict on this row.
    window = 2 if row.split else 1
    cols.x1[i], cols.x0[i] = max(0, max(q1) - window), max(0, max(q0) - window)
    if row.split:
        # The high half starts at t + 2 without an early cycle. Each
        # multiplicand slot reads once, including two reads when A = B.
        r21 = [0] * nb
        for p, reg, half, _f, _m in row.ports:
            if p in (0, 1) and not half and reg in row.reads:
                r21[reg % nb] += 1
        r20 = list(r21)
        # Timing consumers need every transaction. The bank column derives
        # its first-pass counts from the separate operand transactions.
        cols.reads[o:o + 2 * nb] = [q1[b] + r21[b] for b in range(nb)] + \
            [q0[b] + r20[b] for b in range(nb)]
    items = cols.items
    if items is None:
        cols.q1[nb * i:nb * (i + 1)] = q1
        cols.q0[nb * i:nb * (i + 1)] = q0
        return
    # The early cycle is lost to a bank where a hit saved a read or a register repeats.
    e1 = [0 if (b in sl.hb or rep1[b]) else 1 for b in range(nb)]
    e0 = [0 if rep0[b] else 1 for b in range(nb)]
    items.add(i, r1, r0, e1, e0, lt1, lt0, 2 * bank_timing.UNIT if row.split else g)
    # Keep every port use, including hits, because it retires an entry. The
    # position rule is calibrated for clean distinct reads; duplicate, reuse,
    # late and staged forms retain their existing measured timing rule.
    first_ops = []
    for k in range(cols.at[i], len(cols.ops) // 3):
        reg, port, flags = cols.ops[k * 3:k * 3 + 3]
        if port == NO_PORT or flags & F_SECOND:
            continue
        first_ops.append([reg, port, int(not flags & F_HIT or bool(flags & F_READ_ANYWAY))])
    items.operands1[-1] = first_ops
    items.operands0[-1] = [[reg, port, 1] for reg, port, _read in first_ops]
    clean = (not row.split and not row.nib and not row.unported and not row.late
             and not row.yld and not row.pred and len(first_ops) <= 3
             and all(0 <= op[1] <= 2 for op in first_ops)
             and not any(half for _p, _r, half, _f, _m in row.ports)
             and not sl.hb and not any(rep1) and not any(rep0) and not any(lt1)
             and not any(lt0) and len({op[0] for op in first_ops}) == len(first_ops))
    # Keep the measured staged-read window only while a high-pass read can
    # still meet this bank's early cycle. Count minimum issue slots because
    # the integrated multi-warp walk drains one slot per intervening row.
    for reads, late, positioned, current in ((items.r1, items.l1, items.positioned, q1),
                                            (items.r0, items.l0, items.positioned0, q0)):
        previous, elapsed = len(items.row) - 2, 0
        after_split = False
        while previous >= 0:
            elapsed += min(items.gap[previous], bank_timing.UNIT)
            high = reads[nb * previous:nb * (previous + 1)]
            extra = late[nb * previous:nb * (previous + 1)]
            if any(high + extra):
                after_split = (previous > 0 and items.row[previous] == items.row[previous - 1]
                               and not any(cols.region_break[items.row[previous] + 1:i + 1])
                               and any(current[b] and high[b]
                                       and elapsed <= (law.early + high[b] - 1) * bank_timing.UNIT
                                       for b in range(nb)))
                break
            # A high pass has at most two reads in a bank.
            if elapsed > (law.early + 1) * bank_timing.UNIT:
                break
            previous -= 1
        positioned[-1] = clean and not after_split
    if row.split:
        # The next row comes a stall after the second half-row, and no sooner than the row's own
        # gap after its first: a stall-1 row's floor at raw yield 0 counts from the row's issue,
        # as the timing law measures it, not from its second half (stall + 2 = 3, not 2 + 2)
        g2 = max(row.stall * bank_timing.UNIT, g - 2 * bank_timing.UNIT) if row.stall >= 1 else g
        items.add(i, r21, r20, [0] * nb, [0] * nb, [0] * nb, [0] * nb, g2)
        second_ops = [[reg, p, 1] for p, reg, half, _f, _mark in row.ports
                      if p in (0, 1) and not half and reg in row.reads]
        items.operands1[-1] = second_ops
        items.operands0[-1] = second_ops


#: One region's timing, per row from the region's first: waits and marginal costs with reuse
#: and without (ticks), the next issue with, without and conflict-free, walks that hit the
#: limit, and (prefetch1) what each conflict row's prefetch saves.
_RegionRun = namedtuple("_RegionRun", "w1 w0 c1 c0 t1 t0 ti unsettled pf", defaults=(None,))


class _Timing:
    """Phase 2's answer: per row ``stall``/``free``/``wait`` as [with reuse, without] pairs and
    ``pfc`` in cycles; the totals in ticks."""
    __slots__ = ("stall", "free", "wait", "pfc", "over", "span", "sum_cost", "pf_sum", "unsettled")

    def __init__(self, n: int):
        self.stall = [0] * (2 * n)
        self.free = [0] * (2 * n)
        self.wait = [0] * (2 * n)
        self.pfc = [0] * n          # prefetch1: what the row's prefetch saves
        self.over = [0, 0]          # conflict time over the conflict-free run
        self.span = [0, 0, 0]       # the straight-line time: with, without, ideal
        self.sum_cost = [0, 0]
        self.pf_sum = [0, 0]        # rows with a prefetch saving, their cycles (ticks)
        self.unsettled = 0

    def add_region(self, cols: _Columns, i: int, j: int, run: _RegionRun) -> None:
        cy = bank_timing.cycles
        unit = bank_timing.UNIT
        self.unsettled += run.unsettled
        self.over[0] += max(0, run.t1 - run.ti)
        self.over[1] += max(0, run.t0 - run.ti)
        self.span[0] += run.t1
        self.span[1] += run.t0
        self.span[2] += run.ti
        for off in range(j - i):
            m = i + off
            if cols.kind[m] != K_MODEL:
                continue
            a, b = 2 * m, 2 * m + 1
            y1, y0 = cols.x1[m], cols.x0[m]
            d1, d0 = run.c1[off], run.c0[off]
            if d1 or d0:
                self.stall[a], self.stall[b] = cy(d1), cy(d0)
                self.sum_cost[0] += d1
                self.sum_cost[1] += d0
            if y1 or y0:
                self.free[a], self.free[b] = cy(max(0, y1 * unit - d1)), cy(max(0, y0 * unit - d0))
            w1, w0 = run.w1[off], run.w0[off]
            if w1 or w0:
                self.wait[a], self.wait[b] = cy(w1), cy(w0)
            if run.pf and run.pf.get(m):
                self.pfc[m] = cy(run.pf[m])
                self.pf_sum[0] += 1
                self.pf_sum[1] += run.pf[m]
            if cols.unm[m] and (d1 or d0 or w1 or w0):
                # Only a stall or wait changes a shown number.
                cols.flags[m] |= R_UNMEASURED


def _time_regions(law: Law, cols: _Columns, head: Optional[int],
                  edge_rows: List[int]) -> _Timing:
    """Phase 2: time each straight-line region (a lone unknown row is not one). Only the last
    region can run off a ``head`` cut, so only it reports ``edge_rows``."""
    n = cols.n
    tm = _Timing(n)
    items = cols.items
    xi = 0                       # prefetch1: the region's first item
    i = 0
    while i < n:
        j = i + 1
        while j < n and not cols.region_break[j]:
            j += 1
        xj = bisect.bisect_left(items.row, j, xi) if items is not None else xi
        if not (j == i + 1 and cols.kind[i] == K_UNKNOWN):
            at_end = head is not None and j == n
            if items is not None:
                run = _prefetch_runs(law, cols, i, j, xi, xj,
                                     (head, edge_rows) if at_end else None)
            else:
                run = _queue_runs(law, cols, i, j,
                                  (head - i, edge_rows, i) if at_end else None)
            tm.add_region(cols, i, j, run)
        xi = xj
        i = j
    return tm


def _queue_runs(law: Law, cols: _Columns, i: int, j: int, edge) -> _RegionRun:
    """Rows i..j-1 through the queue: with reuse, without, and conflict-free (each read one
    cycle), skipping a run that would repeat another."""
    nb, k = law.nbanks, law.collectors
    g = cols.gt[i:j]
    rq1 = cols.q1[i * nb:j * nb]
    rq0 = cols.q0[i * nb:j * nb]
    w1, c1, t1, u1 = bank_timing.queue_region(rq1, g, k, nb, cols.x1[i:j], edge=edge)
    if rq0 == rq1:
        w0, c0, t0, u0 = w1, c1, t1, 0
    else:
        w0, c0, t0, u0 = bank_timing.queue_region(rq0, g, k, nb, cols.x0[i:j], edge=edge)
    if any(cols.x0[i:j]):
        ideal = [1 if v else 0 for v in rq0]
        ti = bank_timing.queue_region(ideal, g, k, nb, ())[2]
    else:
        ti = t0
    return _RegionRun(w1, w0, c1, c0, t1, t0, ti, u1 + u0)


def _read_blame(it: _Items, nb: int, xi: int, xj: int):
    """Rows whose passes can change timing when capped to one read per bank.

    Displayed conflicts use the low pass's window, but marginal costs and the
    conflict-free reference must also consider its pair and the high pass.
    """
    return tuple({it.row[x] for x in range(xi, xj)
                  if any(reads[x * nb + b] + late[x * nb + b] > 1 for b in range(nb))}
                 for reads, late in ((it.r1, it.l1), (it.r0, it.l0)))


def _prefetch_runs(law: Law, cols: _Columns, i: int, j: int, xi: int, xj: int,
                   edge) -> _RegionRun:
    """Items xi..xj-1 (rows i..j-1) through the prefetch window, as :func:`_queue_runs`.
    Each conflict row also asks what its prefetch is worth; one warp alone cannot say whether
    the early cycle is another warp's."""
    nb = law.nbanks
    it = cols.items
    if (law.operand_lookahead and all(g % bank_timing.UNIT == 0 for g in it.gap[xi:xj])
            and any((it.positioned[x] and it.operands1[x])
                    or (it.positioned0[x] and it.operands0[x]) for x in range(xi, xj))):
        return _operand_runs(law, cols, i, j, xi, xj, edge)
    b1, b0 = _read_blame(it, nb, xi, xj)
    pc1: Dict[int, int] = {}

    def region(r, e, lt, blame, **kw):
        return bank_timing.prefetch_region(xi, xj, r, e, lt, it.gap, it.row, blame, nb,
                                           law.early, law.late_offset, **kw)
    wi1, cd1, t1, u1 = region(it.r1, it.e1, it.l1, b1, pf=b1, pf_out=pc1, edge=edge)
    if it.r1[xi * nb:xj * nb] == it.r0[xi * nb:xj * nb] and \
            it.e1[xi * nb:xj * nb] == it.e0[xi * nb:xj * nb] and \
            it.l1[xi * nb:xj * nb] == it.l0[xi * nb:xj * nb]:
        wi0, cd0, t0, u0 = wi1, cd1, t1, 0
    else:
        wi0, cd0, t0, u0 = region(it.r0, it.e0, it.l0, b0, edge=edge)
    if b0:
        ti = region(it.r0, it.e0, it.l0, set(), cap_all=True)[2]
    else:
        ti = t0
    w1 = [0] * (j - i)
    w0 = [0] * (j - i)
    for x in range(xi, xj):
        w1[it.row[x] - i] += wi1[x - xi]
        w0[it.row[x] - i] += wi0[x - xi]
    c1 = [cd1.get(m, 0) for m in range(i, j)]
    c0 = [cd0.get(m, 0) for m in range(i, j)]
    return _RegionRun(w1, w0, c1, c0, t1, t0, ti, u1 + u0, pc1)


def _operand_runs(law: Law, cols: _Columns, i: int, j: int, xi: int, xj: int, edge):
    from . import operand_timing

    it, nb = cols.items, law.nbanks

    def inputs(r, e, late, operands, positioned):
        return {"row": it.row[xi:xj], "r": r[xi * nb:xj * nb], "e": e[xi * nb:xj * nb],
                "late": late[xi * nb:xj * nb], "gap": it.gap[xi:xj], "start": [i],
                "early": law.early, "late_offset": law.late_offset,
                "operand_lookahead": law.operand_lookahead,
                "operands": operands[xi:xj], "positioned": positioned[xi:xj]}

    p1 = inputs(it.r1, it.e1, it.l1, it.operands1, it.positioned)
    p0 = inputs(it.r0, it.e0, it.l0, it.operands0, it.positioned0)
    b1, b0 = _read_blame(it, nb, xi, xj)
    wi1, c1, t1, u1, pf = operand_timing.region(p1, nb, b1, prefetch_cost=True, edge=edge)
    if p0 == p1:
        wi0, c0, t0, u0 = wi1, c1, t1, 0
    else:
        wi0, c0, t0, u0, _ = operand_timing.region(p0, nb, b0, edge=edge)
    ideal = operand_timing.region(p0, nb, set(), cap_all=True)[2] if b0 else t0
    return _RegionRun([wi1.get(m, 0) for m in range(i, j)],
                      [wi0.get(m, 0) for m in range(i, j)],
                      [c1.get(m, 0) for m in range(i, j)],
                      [c0.get(m, 0) for m in range(i, j)],
                      t1, t0, ideal, u1 + u0, pf)


def row_view(res: dict, i: int) -> Optional[dict]:
    """Row ``i`` of an :func:`analyze` reply as a dict, or None: ``u``/``o`` reason index
    (``n`` outside reads per bank), else ``r`` reads, ``p`` port reads, ``x`` unported reads,
    ``c`` conflict, ``s`` stall, ``f`` free, ``w`` wait (each [with, without]), ``pf``, ``g``
    gap, ``pred``, ``hz``/``hzs`` hazards read/set here."""
    nb = res["banks"]
    kd = res["kind"][i]
    if kd == K_NONE:
        return None
    if kd == K_UNKNOWN:
        return {"u": res["why"][i]}
    rd = res["reads"][2 * nb * i:2 * nb * (i + 1)]
    if kd == K_OUTSIDE:
        return {"o": res["why"][i], "n": rd[:nb]}
    ops = res["ops"][3 * res["at"][i]:3 * res["at"][i + 1]]
    trip = [ops[x:x + 3] for x in range(0, len(ops), 3)]
    rec = {"r": [rd[:nb], rd[nb:]], "p": [t for t in trip if t[1] >= 0]}
    x = sorted(t[0] for t in trip if t[1] < 0)
    if x:
        rec["x"] = x
    if res["flags"][i] & R_PRED:
        rec["pred"] = 1
    for key, name in (("c", "conf"), ("s", "stall"), ("f", "free")):
        rec[key] = res[name][2 * i:2 * i + 2]
    w = res["wait"][2 * i:2 * i + 2]
    if any(w):
        rec["w"] = w
    pf = res.get("pf")
    if pf and pf[i]:
        rec["pf"] = pf[i]
    rec["g"] = res["gap"][i]
    hz = [k for k, h in enumerate(res["hazards"]) if h["row"] == i]
    hzs = [k for k, h in enumerate(res["hazards"]) if h.get("set_at") == i]
    if hz:
        rec["hz"] = hz
    if hzs:
        rec["hzs"] = hzs
    return rec
