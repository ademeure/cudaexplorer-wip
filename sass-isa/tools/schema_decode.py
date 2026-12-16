"""SASS decode surface, served by the Rust engine.

The resident regen-rs `sass serve` (tools/sass_client.py) is the only implementation; semantics
live in regen-rs/crates/core decoder.rs and resolver.rs, with no Python fallback. See docs/assembler.md for command-line examples.

Routing snapshots the schema dict on first use. Adding or removing variants is detected; in-place
edits of a variant's routing fields are not, so call invalidate_schema(schema) after them or use
variant_resolve.build_resolver(schema). SCHEMA_DECODE_ENGINE accepts only `rust`.
"""
from __future__ import annotations

import contextvars
import json
import os
import re
import sys
import threading
from typing import Optional

# The FI codec is shared verbatim with the assembler; bootstrap this dir so a package-qualified
# import still resolves it.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
from float_codec import (  # noqa: E402,F401  (re-exported public surface)
    render_float,
    parse_float,
    lossless_fi_token,
)

import sass_client  # noqa: E402
from rsi_core import forksafe  # noqa: E402


# nvdisasm collapses NaN float-immediates to +QNAN/-QNAN/+SNAN; with this flag on, the engine
# renders raw `0f<bits>` where text would lose information. Off by default (byte-identical to
# nvdisasm); forwarded per request to the server.
_LOSSLESS_FI: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "lossless_fi", default=False
)


def set_lossless_fi(enabled: bool) -> bool:
    """Set lossless FI rendering for this context; returns the previous value for save/restore."""
    prev = _LOSSLESS_FI.get()
    _LOSSLESS_FI.set(enabled)
    return prev


class lossless_fi:
    """`with lossless_fi(): ...` renders NaN payloads etc. as `0f<hex>`."""

    def __enter__(self):
        self._tok = _LOSSLESS_FI.set(True)
        return self

    def __exit__(self, *exc):
        _LOSSLESS_FI.reset(self._tok)
        return False


# Pure bit accessors stay in-process: learners read fields constantly.

def bit_field(ic: int, start: int, length: int) -> int:
    if length == 0:
        return 0
    return (ic >> start) & ((1 << length) - 1)


def group_value(g: dict, ic: int) -> int:
    """Packed value of a modifier_group: `start`/`len`, or `bits` windows LSB-first (HFMA2
    saturation at 77 + 79)."""
    if "bits" in g:
        return field_value(g["bits"], ic)[0]
    return bit_field(ic, g.get("start", 0), g.get("len", 0))


def field_value(bits, ic: int) -> tuple[int, int]:
    """(value, total_length) from [start, len] windows, LSB-first in declared order."""
    v = 0
    consumed = 0
    for st, ln in bits:
        v |= bit_field(ic, st, ln) << consumed
        consumed += ln
    return v, consumed


def read_windows(ic: int, wins) -> int:
    """Packed value of `wins`: the one read loop, shared with the assembler and roundtrip."""
    return field_value(wins, ic)[0]


def write_windows(ic: int, wins, value: int) -> int:
    """Inverse of read_windows: the one write loop."""
    shift = 0
    for st, ln in wins:
        mask = (1 << ln) - 1
        ic = (ic & ~(mask << st)) | (((value >> shift) & mask) << st)
        shift += ln
    return ic


# nvdisasm pre-modifier syntax for operand flags, outer to inner.
PRE_MODIFIER_FLAGS = {
    "cABS": ("|", "|"),
    "cNEG": ("-", ""),
    "cNOT": ("!", ""),
    "cINV": ("~", ""),
}

# Modifier-group value names nvdisasm never emits.
SUPPRESSED_MOD_VALUES = re.compile(r"^(INVALID\d*|UNKNOWN\d*|\?+.*)$")

# A token not in modifier_order inherits its emitting field's render slot (decoder.rs
# order_modifiers); SCHEMA_DECODE_FIELD_ANCHOR=0 restores the legacy order for A/B.
_FIELD_ANCHOR = os.environ.get("SCHEMA_DECODE_FIELD_ANCHOR", "1") != "0"


def bundle_inner_kind(kind: str) -> str | None:
    """The single inner kind of a bracketed kind (`[R]`, `a[R]`, `tmem[R]`), mirroring Rust
    bundle_inner_kind."""
    if not kind:
        return None
    if kind.startswith("[") and kind.endswith("]"):
        inside = kind[1:-1]
        if inside in ("R", "UR", "I", "UP", "P"):
            return inside
    for prefix in ("a", "tmem"):
        if kind.startswith(prefix + "[") and kind.endswith("]"):
            inside = kind[len(prefix) + 1:-1]
            if inside in ("R", "UR", "I"):
                return inside
    return None


# The server is held to this table (re-sent when it changes).

MODIFIER_ORDER: dict[str, list[str]] = {}


def load_modifier_order(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path) as f:
        data = json.load(f)
    MODIFIER_ORDER.clear()
    MODIFIER_ORDER.update({k: list(v) for k, v in data.items()})


def load_modifier_order_from_schema(schema: dict) -> None:
    """Install the schema's embedded `_modifier_order` when present, else tools/modifier_order.json.

    Presence, not truthiness: an empty table is a gen1 schema saying no overlay applies, and falling
    back to the seed there caused 10,364 MOD_ORDER failures on SM103a. Every consumer decoding
    against a specific schema should set up its order through here.
    """
    if "_modifier_order" in schema:
        emb = schema["_modifier_order"] or {}
        MODIFIER_ORDER.clear()
        MODIFIER_ORDER.update({k: list(v) for k, v in emb.items()})
    else:
        load_modifier_order(ORDER_PATH)


ORDER_PATH = os.path.join(_THIS_DIR, "modifier_order.json")
load_modifier_order(ORDER_PATH)


# _MODIFIER_ORDER is one process-wide table and the last loader wins: two consumers decoding against
# different tables render each other's order (`F2F.F64.F32` read as `F2F.F32.F64` on
# sm_100a/sm_120a). A caller that knows its schema passes order=schema_modifier_order(schema)
# instead.

_SEED_ORDER: list = []
_SCHEMA_ORDERS: dict = {}  # id(schema) -> (schema, emb, table, digest); the pinned schema keeps its id.
_SCHEMA_ORDERS_MAX = 32
_ORDER_LOCK = forksafe.fresh(threading.Lock())


def _seed_order_table() -> dict:
    with _ORDER_LOCK:
        if not _SEED_ORDER:
            table: dict = {}
            if os.path.exists(ORDER_PATH):
                with open(ORDER_PATH) as f:
                    table = {k: list(v) for k, v in json.load(f).items()}
            _SEED_ORDER.append(table)
        return _SEED_ORDER[0]


_NO_EMB = object()


def _schema_order_entry(schema: dict):
    emb = schema.get("_modifier_order", _NO_EMB)
    with _ORDER_LOCK:
        ent = _SCHEMA_ORDERS.get(id(schema))
        # Identity first, then contents: an in-place edit of the embedded table must change the result.
        if (ent is not None and ent[0] is schema and ent[1] is emb
                and (emb is _NO_EMB or ent[2] == (emb or {}))):
            return ent
    if emb is _NO_EMB:
        table = _seed_order_table()
    else:
        table = {k: list(v) for k, v in (emb or {}).items()}
    digest = modifier_order_digest(table)
    ent = (schema, emb, table, digest)
    with _ORDER_LOCK:
        while len(_SCHEMA_ORDERS) >= _SCHEMA_ORDERS_MAX:
            _SCHEMA_ORDERS.pop(next(iter(_SCHEMA_ORDERS)))
        _SCHEMA_ORDERS[id(schema)] = ent
    return ent


def seed_modifier_order() -> dict:
    """The Gen-2 seed table, read once; read-only. Files kbox wrote before 2026-10-01 carry its
    spellings."""
    return _seed_order_table()


def schema_modifier_order(schema: dict) -> dict:
    """The table load_modifier_order_from_schema would install, without touching _MODIFIER_ORDER;
    for order=. Memoized; read-only."""
    return _schema_order_entry(schema)[2]


def schema_modifier_order_digest(schema: dict) -> str:
    """Memoized digest of schema_modifier_order(schema), for memo keys of decoded text."""
    return _schema_order_entry(schema)[3]


def modifier_order_digest(table: dict) -> str:
    import hashlib
    blob = json.dumps(table, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# The table install and the decode it serves are one step; inline decodes all go to one server
# anyway. (_ORDER_LOCK is declared above _seed_order_table.)


def parse_cuobjdump_hex(hex_str: str) -> int:
    """Two 16-hex-char MSB-first u64 chunks: low 64 bits first, then high."""
    if len(hex_str) != 32:
        return 0
    lo = int(hex_str[:16], 16)
    hi = int(hex_str[16:], 16)
    return lo | (hi << 64)


# id(schema) -> [SassServeClient, schema, variants-key, spilled-path|None]. The pinned schema keeps
# its id; the variants key detects add/remove; spilled-path is None for register_schema_path files.
# A bind_schema_path entry has no client until a word routes, and adds [file path, file statkey].

ENGINE_CLIENTS: dict = {}
ENGINE_LAST: list = []


def _readable(path: str) -> bool:
    """Whether a server started on `path` could read it. A read jail (Landlock) lets a stat through but
    refuses the open, so a client on a spill the jail hides (a forked op worker's parent's, or an earlier
    op's temp dir) would start a server that dies on its first word."""
    try:
        os.close(os.open(path, os.O_RDONLY))
        return True
    except OSError:
        return False


def _spill_schema(schema: dict) -> str:
    """Spill `schema` once per (in)validation. Removed by invalidate_schema, atexit, or the pid-
    tagged reap when the owner was killed: on tmpfs there is no tempdir policy (4688 orphans
    measured on GB202)."""
    fd, path = sass_client.spill_tempfile("schema_decode_engine_")
    with os.fdopen(fd, "w") as f:
        if isinstance(schema, dict):
            json.dump(schema, f)
        else:   # the viewer's native store (viewerstore.Doc), written one variant at a time
            schema.dump_json(f)
    return path


def _sync_modorder(cli, order: Optional[dict] = None) -> None:
    """Set this server's modifier order explicitly for standalone session operations."""
    cli.set_modifier_order(MODIFIER_ORDER if order is None else order)


def _variants_key(schema: dict):
    var = schema.get("variants") or {}
    # Also catches a balanced remove-one-add-one; same-key replacement still needs
    # invalidate_schema.
    return (id(var), len(var), next(reversed(var)) if var else None)


def register_schema_path(schema: dict, path: str):
    """Bind a parsed schema to its file so the engine serves it without a spill."""
    ent = ENGINE_CLIENTS.get(id(schema))
    if ent is None or ent[0] is None:
        ent = [sass_client.SassServeClient(path), schema, _variants_key(schema), None]
        ENGINE_CLIENTS[id(schema)] = ent
    ENGINE_LAST[:] = [ent[0]]
    return ent[0]


def bind_schema_path(schema: dict, path: str) -> None:
    """Route this parsed schema on the file at `path`, as register_schema_path does, but start no
    engine until a word routes. The caller vouches that the file routes as the schema does, so a
    process that already runs an engine on that file runs no second one. Once the file changes, words
    route on a spill of the parsed schema instead, so the answers stay the loaded schema's. Raises
    OSError when the file is gone."""
    if id(schema) not in ENGINE_CLIENTS:
        path = os.path.realpath(path)
        ENGINE_CLIENTS[id(schema)] = [None, schema, _variants_key(schema), None,
                                      path, sass_client._statkey(path)]


def _bound_file_changed(ent: list) -> bool:
    if len(ent) < 6:
        return False
    try:
        return sass_client._statkey(ent[4]) != ent[5]
    except OSError:
        # A live engine still holds a deleted file's schema; a respawn raises, and
        # find_variant_keys spills then.
        return False


def _bound_client(path: str):
    """A client on a bound file. A start that fails or is refused (the ISA viewer's memory ceiling)
    leaves no server entry behind."""
    try:
        return sass_client.SassServeClient(path)
    except BaseException:
        sass_client.drop_server(path)
        raise


def invalidate_schema(schema: dict) -> None:
    """Drop this schema object's server and spill; call after in-place edits of routing fields."""
    ent = ENGINE_CLIENTS.pop(id(schema), None)
    if ent is None or ent[0] is None:
        return
    if ENGINE_LAST and ENGINE_LAST[0] is ent[0]:
        ENGINE_LAST.clear()
    sass_client.drop_server(ent[0].schema_path)
    if ent[3]:
        sass_client.release_spill(ent[3])


def _spilled_client(path: str):
    """A client on the spill `path`. A start that fails or is refused (the ISA viewer's memory
    ceiling) leaves neither the spill nor a server entry behind."""
    try:
        return sass_client.SassServeClient(path)
    except BaseException:
        sass_client.drop_server(path)
        sass_client.release_spill(path)
        raise


def _client_for(schema: dict):
    ent = ENGINE_CLIENTS.get(id(schema))
    if ent is not None and (ent[2] != _variants_key(schema) or _bound_file_changed(ent)
                            or (ent[3] and not _readable(ent[3]))):   # its spill is gone or hidden
        if ENGINE_CLIENTS.get(id(schema)) is ent:   # not one another thread has just made
            invalidate_schema(schema)
        ent = None
    if ent is None:
        path = _spill_schema(schema)
        ent = [_spilled_client(path), schema, _variants_key(schema), path]
        ENGINE_CLIENTS[id(schema)] = ent
    elif ent[0] is None:
        ent[0] = _bound_client(ent[4])
    ENGINE_LAST[:] = [ent[0]]
    return ent[0]


# set_any_client_own: the inline ops' own server, on an empty schema ([] until the first op). A forked
# child starts its own: the parent's server and spill stay the parent's to stop
_OWN_CLIENT: list = forksafe.fresh([])
_OWN = {"on": False, "lock": forksafe.fresh(threading.Lock())}


def set_any_client_own(on: bool) -> bool:
    """Run the inline ops on a server of their own, on an empty schema, rather than on the most
    recent schema's (any_client); returns the previous setting. A process that releases schemas
    while requests run (the ISA viewer under its memory ceiling) turns it on, because releasing a
    schema stops its server and removes its spill under an op that borrowed it. Off again, the own
    server goes."""
    with _OWN["lock"]:
        prev, _OWN["on"] = _OWN["on"], bool(on)
        if not on and _OWN_CLIENT:
            path = _OWN_CLIENT.pop().schema_path
            sass_client.drop_server(path)
            sass_client.release_spill(path)
    return prev


def _respawnable(cli) -> bool:
    """True when ``cli`` is a client whose schema file this process can still read. The server starts
    again from that file after park_idle stops it or it crashes, so a removed file (a temp-dir sweep,
    the reported case) or one a read jail hides (_readable) would fail every later decode of the process. A gone
    client of any_client's own is stopped with its spill; one of a schema's stays that schema's."""
    if cli is None or _readable(cli.schema_path):
        return cli is not None
    if not any(ent[0] is cli for ent in list(ENGINE_CLIENTS.values())):
        sass_client.drop_server(cli.schema_path)
        sass_client.release_spill(cli.schema_path)
    return False


def any_client():
    """Inline ops ship their variant, so any server will do: the most recent, else one on an empty
    schema (always that one under set_any_client_own). Most callers hold no lock, so each reads the
    held client once."""
    if _OWN["on"]:
        with _OWN["lock"]:
            if not _respawnable(_OWN_CLIENT[0] if _OWN_CLIENT else None):
                _OWN_CLIENT[:] = [_spilled_client(_spill_schema({"variants": {}}))]
            return _OWN_CLIENT[0]
    held = ENGINE_LAST[:1]
    if _respawnable(held[0] if held else None):
        return held[0]
    cli = _spilled_client(_spill_schema({"variants": {}}))
    ENGINE_LAST[:] = [cli]
    return cli


def require_op(cli, op: str):
    if op not in cli.ops:
        raise RuntimeError(
            f"sass serve at {sass_client.SASS_BIN} lacks the `{op}` op — "
            f"rebuild it with `make sass-native` at the repo root")
    return cli


def decode_ic(v: dict, ic: int, *, order: Optional[dict] = None) -> str:
    """Decode `ic` against the (possibly mutated) variant `v`. `order` defaults to MODIFIER_ORDER,
    which any loader may change."""
    with _ORDER_LOCK:
        cli = any_client()
        return cli.decv([ic], variant=v, lossless_fi=_LOSSLESS_FI.get(),
                        anchor=_FIELD_ANCHOR, order=MODIFIER_ORDER if order is None else order)[0]


def decode_ics(v: dict, ics, *, order: Optional[dict] = None) -> list[str]:
    ics = list(ics)
    with _ORDER_LOCK:
        cli = any_client()
        out = cli.decv(ics, variant=v, lossless_fi=_LOSSLESS_FI.get(),
                       anchor=_FIELD_ANCHOR, order=MODIFIER_ORDER if order is None else order)
    if len(out) != len(ics):
        raise RuntimeError(
            f"decv returned {len(out)} results for {len(ics)} ics"
        )
    return out


def decode_groups(groups, *, order: Optional[dict] = None):
    """Decode groups of (inline variant, words) with one modifier-order session."""
    with _ORDER_LOCK:
        cli = any_client()
        return cli.decv_groups(groups, lossless_fi=_LOSSLESS_FI.get(), anchor=_FIELD_ANCHOR,
                               order=MODIFIER_ORDER if order is None else order)


def find_variant(schema: dict, ic: int) -> Optional[dict]:
    """Route `ic` -> the identical `schema["variants"][vk]` object, or None."""
    vk = find_variant_key(schema, ic)
    return None if vk is None else schema["variants"][vk]


def find_variant_key(schema: dict, ic: int) -> Optional[str]:
    return find_variant_keys(schema, [ic])[0]


def find_variant_keys(schema: dict, ics) -> list:
    """[vk | None, ...]; a key the schema has since deleted triggers one re-spill."""
    ics = list(ics)
    if not schema.get("variants"):
        return [None] * len(ics)
    for _fresh in (False, True):
        try:
            vks = _client_for(schema).routen(ics)
        except FileNotFoundError:
            # Our spill and its server are gone; the snapshot is reproducible, so spill again.
            if _fresh:
                raise
            invalidate_schema(schema)
            continue
        live = schema["variants"]
        if all(vk is None or vk in live for vk in vks):
            return vks
        invalidate_schema(schema)
    return [vk if vk is None or vk in live else None for vk in vks]


def parse_hex_routed(schema: dict, hex_str: str, strict: bool = False):
    """(ic, variant) for a 32-hex-char word, trying hi64|lo64 only when lo64|hi64 routes nowhere.

    Not fail-closed: when the wrong order routes to a valid variant, a confidently wrong instruction
    comes back (on sm_120a, 000fc200001e0908...14167381 reads as MUFU instead of LDG.E).
    sass_assemble.py prints hi64|lo64. strict=True routes both and raises ValueError on
    disagreement.
    """
    ic = parse_cuobjdump_hex(hex_str)
    v = find_variant(schema, ic)
    if len(hex_str) == 32:
        if v is None or strict:
            alt = parse_cuobjdump_hex(hex_str[16:] + hex_str[:16])
            av = find_variant(schema, alt)
            if v is None:
                if av is not None:
                    return alt, av
            elif av is not None and av != v:
                raise ValueError(
                    f"ambiguous word order for {hex_str}: canonical routes to "
                    f"{v.get('ins_key')!r}, swapped routes to "
                    f"{av.get('ins_key')!r} — pass the bytes in a known order "
                    "instead of guessing")
    return ic, v


def operand_str(o: dict, ic: int, base_name: str = "",
                variant: dict | None = None) -> str:
    """Render one operand for `ic`; f64hi/bf16 context derives from `variant` as in decode."""
    return operand_strs(o, [ic], base_name, variant)[0]


def operand_strs(o: dict, ics, base_name: str = "",
                 variant: dict | None = None) -> list[str]:
    cli = require_op(any_client(), "opstr")
    return cli.opstr(list(ics), operand=o, base_name=base_name,
                     variant=variant, lossless_fi=_LOSSLESS_FI.get())


def render_sub(sub: dict, ic: int, base_name: str = "") -> str:
    """Render one sub-operand token."""
    cli = require_op(any_client(), "opstr")
    return cli.opstr([ic], sub=sub, base_name=base_name,
                     lossless_fi=_LOSSLESS_FI.get())[0]


def render_base(kind: str, v: int, length: int, base_name: str = "",
                imm_signed: bool | None = None, force_double_hi: bool = False,
                bf16: bool = False) -> str:
    """Render a kind token for a raw field value."""
    cli = require_op(any_client(), "opstr")
    base = {"kind": kind, "length": length, "imm_signed": imm_signed,
            "force_double_hi": force_double_hi, "bf16": bf16}
    return cli.opstr([v], base=base, base_name=base_name,
                     lossless_fi=_LOSSLESS_FI.get())[0]


def operand_decorated(o: dict, v: dict, ic: int) -> bool:
    """Decorated-sentinel predicate gating `emit: nonsentinel/nonzero` elisions."""
    cli = require_op(any_client(), "opdec")
    return cli.opdec(v, o, [ic])[0]


def conditional_holds(v: dict, ic: int, when) -> bool:
    """Evaluate a conditional_modifiers `when` clause list."""
    return any_client().condholds(v, [ic], when)[0]


def conditional_holds_many(v: dict, ics, when) -> list[bool]:
    return any_client().condholds(v, list(ics), when)


def routing_disqualified(v: dict, ic: int) -> bool:
    """True iff a routing_disqualify clause fires (the Resolver's own predicate)."""
    return any_client().routedisq(v, [ic])[0]


_ENGINE = os.environ.get("SCHEMA_DECODE_ENGINE", "rust")
if _ENGINE != "rust":
    raise RuntimeError(
        f"SCHEMA_DECODE_ENGINE={_ENGINE!r}: the Python renderer was deleted "
        "(single-decoder migration, 2026-07-11) — the Rust engine is the only "
        "implementation. Unset the variable or set it to 'rust'.")


def f2fp_explain(schema: dict, v: Optional[dict], ic: int, text: str) -> dict:
    """Layer-model explanation via tools/f2fp/layers.py, or an `available: False` record. Never
    raises."""
    try:
        f2fp_dir = os.path.join(_THIS_DIR, "f2fp")
        if f2fp_dir not in sys.path:
            sys.path.insert(0, f2fp_dir)
        import layers as _layers
    except ImportError as exc:              # pragma: no cover - defensive
        return {"available": False, "reason": f"f2fp layers module unavailable: {exc}"}
    arch = schema.get("arch")
    if not arch:
        return {"available": False, "reason": "schema declares no arch"}
    vk = mnemonic = None
    opcode_int = None
    if v is not None:
        vk = v.get("ins_key")
        mnemonic = v.get("base_name")
        op = v.get("opcode")
        if isinstance(op, dict):
            opcode_int = op.get("value")
        elif isinstance(op, int):
            opcode_int = op
    return _layers.explain_instruction(
        arch, ic=ic, vk=vk, opcode_int=opcode_int, mnemonic=mnemonic,
        rendered_text=text)


if __name__ == "__main__":
    _USAGE = ("usage: schema_decode.py [--explain [--json]] [<schema.json>] "
              "<32-hex-char instruction>\n"
              "  hex = the two 64-bit cuobjdump comment words concatenated "
              "(lo64 then hi64; the swapped order is auto-detected)\n"
              "  schema defaults to $SASS_ISA_SCHEMA, else the in-tree "
              "schema.json above this tool\n"
              "  --explain  additionally print the F2FP layer-model axes table "
              "(ILLEGAL / COUPLED / ALIAS / ELIDED) for family opcodes that "
              "have measured layer data; silent for everything else\n"
              "  --json     with --explain, emit the structured record instead "
              "of the table")
    _args = sys.argv[1:]
    if any(a in ("-h", "--help") for a in _args):
        print(_USAGE)
        raise SystemExit(0)
    _explain = "--explain" in _args
    _explain_json = "--json" in _args
    _args = [a for a in _args if a not in ("--explain", "--json")]
    if _explain_json and not _explain:
        raise SystemExit(f"error: --json requires --explain\n{_USAGE}")

    def _hex32(s):
        d = s.lower().removeprefix("0x")
        return d if len(d) == 32 and not set(d) - set("0123456789abcdef") else None

    if len(_args) == 2:
        schema_path, hex_str = _args
        hex_digits = _hex32(hex_str)
        if hex_digits is None:
            raise SystemExit(f"error: instruction must be exactly 32 hex chars, "
                             f"got {len(hex_str.lower().removeprefix('0x'))}: "
                             f"{hex_str!r}\n{_USAGE}")
    elif len(_args) == 1 and _hex32(_args[0]):
        schema_path = os.environ.get("SASS_ISA_SCHEMA") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "schema.json")
        hex_digits = _hex32(_args[0])
    elif not _args:
        print(_USAGE, file=sys.stderr)
        raise SystemExit(2)
    else:
        raise SystemExit("error: expected [<schema.json>] <32-hex instruction>, "
                         f"got: {' '.join(_args[:4])!r}\n{_USAGE}")
    try:
        with open(schema_path, encoding="utf-8") as _f:
            schema = json.load(_f)
    except FileNotFoundError:
        raise SystemExit(f"error: schema not found: {schema_path}\n{_USAGE}")
    register_schema_path(schema, schema_path)
    load_modifier_order_from_schema(schema)
    ic, v = parse_hex_routed(schema, hex_digits)
    print("variant:", v.get("ins_key") if v else None)
    if v is None:
        print("error: no variant routes this instruction", file=sys.stderr)
        raise SystemExit(1)
    _text = decode_ic(v, ic)
    print(_text)
    if _explain:
        _ex = f2fp_explain(schema, v, ic, _text)
        if _explain_json:
            print(json.dumps(_ex, indent=1, sort_keys=True))
        else:
            f2fp_dir = os.path.join(_THIS_DIR, "f2fp")
            if f2fp_dir not in sys.path:
                sys.path.insert(0, f2fp_dir)
            import layers as _layers
            print()
            print(_layers.format_explain(_ex))
