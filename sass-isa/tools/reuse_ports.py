#!/usr/bin/env python3
"""Which datapath port each register operand of an instruction reads
through — read from the schema's per-variant reuse-bit fields.

The operand-reuse cache keeps one entry per (port, register bank) per
SMSP (measured on sm_100a, B200). The instruction's reuse
nibble (bits 122..125) flags one port each: bit 122 + k says "keep what
port k read". The schema names, per variant, WHICH operand each bit
belongs to (``operands[i]["reuse_bit"]``, oracle-adjudicated by
``adjudicate_reuse_bits.py``), and where that operand's register
number sits in the word (``operands[i]["bits"]``). So one lookup names
the (port, register) key of every reuse-capable read of a row, from
its encoding alone. A text position is NOT a port (FADD R,R,R reads
A/C, MOV reads through B, F2FP.PACK_AB A/B but MERGE_C B/C); this
module is the one place that answers the question from the schema.

    rp = load("sm_100a")                 # memoized per schema file
    row = rp.ports(ic)                   # ic: the 128-bit encoding
    row.reads      -> (PortRead(port=0, operand=1, kind="R", reg=28), ...)
    row.reason     -> None, or why the schema names no port for this row
    row.others     -> ((operand, kind, reg), ...): the variant's register
                      operands with NO reuse-bit field (destinations and
                      port-less sources, operand order)
    row.mnemonic   -> "IMAD.WIDE": the variant's opcode + constant modifiers
    rp.slot_of_bit(ic, 0)  -> operand index reuse bit 122 belongs to
    rp.cached(ic)  -> the PortRead entries whose bit is SET in ``ic``

A row the schema cannot name (no variant routes the word, or the
variant carries no reuse-bit field) comes back with ``reads=()`` and a
``reason`` in words; the caller decides what to do (ktime lets such a
row keep a reuse window open, which is the safe direction). Routing
uses the in-process resolver (``variant_resolve``), the sanctioned
mirror of the Rust one, so no server is needed.

Consumers: KernelScope ktime (``lineinfo_split.ktime.model.schema_ports``)
and the SASS pane's register-bank model (``lineinfo_split.bankmodel``),
both through ``_extern.import_from_tools``. CLI for humans:
``python reuse_ports.py sm_100a 0x<32 hex digits> [...]``.
"""
from __future__ import annotations

import json
import os
import sys
import time

from rsi_core import identity, treewalk
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from variant_resolve import build_resolver
from schema_decode import bit_field

__all__ = ["REUSE_BIT0", "PortRead", "RowPorts", "ReusePorts",
           "ReusePortsUnavailable", "load", "schema_path"]

# Reuse bit of port 0; port k is bit 122 + k.
REUSE_BIT0 = 122
PORTS = 4


class ReusePortsUnavailable(RuntimeError):
    """The schema for the arch is not readable (missing file, bad JSON)."""


@dataclass(frozen=True)
class PortRead:
    """One register read the schema puts on a reuse port."""
    port: int  # 0..3: reuse bit 122 + port.
    operand: int
    kind: str
    reg: int        # the register number read through that port


@dataclass(frozen=True)
class RowPorts:
    """What the schema says about one encoding's reuse ports."""
    variant: Optional[str]
    reads: Tuple[PortRead, ...]
    reason: Optional[str] = None  # None = the schema named the ports.
    # R/UR operands with no reuse-bit field, (operand index, kind, reg) in operand order
    # (destinations and port-less sources alike), so a consumer can tell a port-less source from a
    # wide operand's high half.
    others: Tuple[Tuple[int, str, int], ...] = ()
    # base_name + constant_modifiers (e.g. "IMAD.WIDE"); None when nothing routes.
    mnemonic: Optional[str] = None

    @property
    def named(self) -> bool:
        return self.reason is None

    def port_of_reg(self, reg: int, kind: str = "R"):
        """The ports ``reg`` is read through (a register may sit on two)."""
        return tuple(r.port for r in self.reads
                     if r.reg == reg and r.kind == kind)


def schema_path(arch: str, root: Optional[str] = None) -> str:
    """``<root>/schemas/<arch>/schema.json``; root = this checkout."""
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "schemas", str(arch), "schema.json")


class ReusePorts:
    """The reuse-port map of one arch's schema, memoized per encoding."""

    def __init__(self, arch: str, schema: dict, path: str = ""):
        self.arch = str(arch)
        self.path = path
        self._resolve = build_resolver(schema)
        self._layout: Dict[str, tuple] = {}
        # vk -> ((operand index, kind, (start, len)), ...) for RowPorts.others.
        self._others: Dict[str, tuple] = {}
        self._mnemonic: Dict[str, str] = {}
        # vk -> ((port, operand index, kind, (start, len)), ...).
        for vk, v in (schema.get("variants") or {}).items():
            base = v.get("base_name")
            if isinstance(base, str) and base:
                mods = [str(m) for m in (v.get("constant_modifiers") or [])]
                self._mnemonic[vk] = ".".join([base] + mods)
            oth = []
            for i, o in enumerate(v.get("operands") or []):
                bits = o.get("bits") or []
                if (o.get("reuse_bit") is None and o.get("kind") in ("R", "UR")
                        and len(bits) == 1):
                    oth.append((i, str(o["kind"]),
                                (int(bits[0][0]), int(bits[0][1]))))
            if oth:
                self._others[vk] = tuple(oth)
            lay = []
            for i, o in enumerate(v.get("operands") or []):
                b = o.get("reuse_bit")
                if b is None:
                    continue
                port = int(b) - REUSE_BIT0
                bits = o.get("bits") or []
                if not (0 <= port < PORTS) or len(bits) != 1:
                    # A port outside the nibble or a split register field.
                    lay = None
                    break
                lay.append((port, i, str(o.get("kind") or "?"),
                            (int(bits[0][0]), int(bits[0][1]))))
            if lay:
                lay.sort()
                self._layout[vk] = tuple(lay)
        self._variant_key = {id(v): vk for vk, v in
                             (schema.get("variants") or {}).items()}
        self._memo: Dict[int, RowPorts] = {}

    def ports(self, ic: int) -> RowPorts:
        """The reuse-port reads of encoding ``ic`` (memoized)."""
        ic = int(ic)
        hit = self._memo.get(ic)
        if hit is not None:
            return hit
        v = self._resolve(ic)
        if v is None:
            out = RowPorts(None, (), f"no {self.arch} variant routes this "
                                     f"encoding")
        else:
            vk = self._variant_key.get(id(v))
            lay = self._layout.get(vk)
            oth = tuple((i, kind, bit_field(ic, st, ln))
                        for i, kind, (st, ln) in self._others.get(vk, ()))
            mn = self._mnemonic.get(vk)
            if not lay:
                out = RowPorts(vk, (), f"{vk} has no reuse-bit field on any "
                                       f"operand", oth, mn)
            else:
                out = RowPorts(vk, tuple(
                    PortRead(port, i, kind, bit_field(ic, st, ln))
                    for port, i, kind, (st, ln) in lay), None, oth, mn)
        if len(self._memo) > 65536:
            self._memo.clear()
        self._memo[ic] = out
        return out

    def slot_of_bit(self, ic: int, k: int) -> Optional[int]:
        """Operand index reuse bit 122 + k belongs to, or None."""
        for r in self.ports(ic).reads:
            if r.port == k:
                return r.operand
        return None

    def cached(self, ic: int) -> Tuple[PortRead, ...]:
        """The reads whose reuse bit is SET in ``ic``."""
        ic = int(ic)
        return tuple(r for r in self.ports(ic).reads
                     if (ic >> (REUSE_BIT0 + r.port)) & 1)


_LOADED: Dict[str, Tuple[tuple, ReusePorts]] = {}
_VARIANT_PROJ_KEYS = (
    "opcode", "opcode_parts", "routing_disqualify", "route_when", "reserved_bits",
    "base_name", "constant_modifiers", "reuse_gate_bit", "operands",
)


def _project_schema(schema: dict) -> dict:
    """Keep only the fields ReusePorts and build_resolver read from schema.json."""
    proj = {k: schema[k] for k in ("arch", "control_legality") if k in schema}
    proj["variants"] = {
        vk: {k: v[k] for k in _VARIANT_PROJ_KEYS if k in v}
        for vk, v in (schema.get("variants") or {}).items()
    }
    return proj


def _proj_store() -> Optional[identity.Store]:
    root = identity.cache_root()
    return None if root is None else identity.Store(os.path.join(root, "reuse-ports-proj"))


def load(arch: str, root: Optional[str] = None) -> ReusePorts:
    """The arch's map, memoized on schema file identity; ReusePortsUnavailable when absent or
    unreadable."""
    path = schema_path(arch, root)
    # resolved once, so the stat and the read below see the same file: a link switched to another schema between
    # them would keep that schema's map under this one's signature
    real_path = os.path.realpath(path)
    stat_ns = time.time_ns()       # the moment of the stat, which the settled test below measures from
    try:
        st = os.stat(real_path)
    except OSError as e:
        raise ReusePortsUnavailable(
            f"no schema for {arch} at {path}: {e.strerror}")
    ident = identity.stat_sig(st)
    hit = _LOADED.get(path)
    if hit is not None and hit[0] == ident:
        return hit[1]
    store = _proj_store()
    schema = store.get(real_path) if store is not None else None
    if not (isinstance(schema, dict) and "variants" in schema):
        try:
            with identity.reading() as reading:
                identity.note(real_path)
                with open(real_path) as f:
                    raw = json.load(f)
        except (OSError, ValueError) as e:
            raise ReusePortsUnavailable(f"cannot read schema {path}: {e}")
        schema = _project_schema(raw)
        if store is not None:
            store.put(real_path, reading.capture(), schema)
    rp = ReusePorts(arch, schema, path)
    # a schema changed within the racy window can be rewritten in the same clock tick at the same size, which keeps
    # its stat signature, so only a settled one is remembered (rsi_core.identity's guard, RACY_NS). Settled means
    # settled when it was stat'ed: the clock read after the parse above, which takes up to a second, would call a
    # schema written just before the stat settled
    if treewalk.is_settled(ident, stat_ns):
        _LOADED[path] = (ident, rp)
    return rp


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__)
        return 2
    rp = load(argv[0])
    for word in argv[1:]:
        ic = int(word, 16)
        row = rp.ports(ic)
        print(f"{ic:#034x} {row.variant or '-'}: "
              + (row.reason or " ".join(
                  f"port{r.port}={r.kind}{r.reg}(op{r.operand})"
                  + ("*" if (ic >> (REUSE_BIT0 + r.port)) & 1 else "")
                  for r in row.reads)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
