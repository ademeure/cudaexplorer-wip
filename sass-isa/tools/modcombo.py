#!/usr/bin/env python3
"""Modifier-combination search: WHICH VARIANTS CAN EMIT THIS SET OF MODIFIERS.

    given tokens T = {E, 128, STRONG, SYS}, which variants have a MODIFIER
    ASSIGNMENT whose rendered tokens cover T — and what is that assignment?

CARRIER = any schema record that can print a named token, as the Rust decoder
reads them:

  1. instruction `modifier_groups`
  2. instruction `flags` (gated by when_bit_set/when_bit_clear;
     `status:"ignored"` never renders)
  3. `constant_modifiers`, always emitted
  4. `conditional_modifiers`, emitted when `when` holds
  5. operand `modifier_group` / `extra_modifier_groups` / `flags`
  6. sub-operand equivalents of 5
  7. `.reuse`: the operand's reuse_bit gated by the variant's reuse_gate_bit
  8. per-operand and per-sub-operand `constant_post` tokens

Known gaps: group `emit_when`, `conditional_modifiers.when` and operand
`emit_when` are carried as `when` metadata but not solved, so a gated token can
be over-claimed at the schema-only tier (`confirm` then demotes it to
`render-misses-tokens`). `attach`/`value_attach` slots are not modelled. An
operand with `emit:"never"` and no `emit_force_when` is excluded.

Tokens of a value follow the decoder: `compound:true` groups emit one token,
others split on `.`; INVALID/UNKNOWN/? components are suppressed unless the
group is `faithful:true`, which prints them verbatim.

Exclusivity: one choice per carrier. That makes `E,STRONG,SYS,PRIVATE`
unsatisfiable on sm_103a (one 4-bit group names those tokens, never all three
at once) while sm_75 supports it with three separate carriers; the verdict is
per arch, so the schema is read rather than a rule restated
(CrossArchExclusivity pins both halves).

Window conflict: carriers may share bits, so every chosen value is written into
a scratch word and read back; conflicting assignments are rejected and the
solver backtracks.

SUPPORTED(v, T) is a hypothesis that `confirm()` upgrades:

  schema-only      an assignment exists; nothing was encoded yet
  routed           the assembled word routes back to this vk via
                   schema_decode.find_variant_keys and its text covers T on
                   token boundaries
  routes-elsewhere the word routes to a different vk (reported, never dropped)
  unencodable      no seed produced a word that routes back to the variant
  renders-reserved-only  under clean_only, every routed word printed a reserved
                   spelling from a group the assignment never touched

`synthesize(..., oracle=True)` adds nvdisasm through `rsi_core.nvdisasm`.

Corpus evidence is head-granular: `corpus_attest.head_combos` counts rows per
(vk, head), so "off-corpus" means "no witnessed head covers it". `corpus_scan`
re-derives that from the raw row cache: a second computation over the same
corpus, not an independent authority.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import itertools
import json
import os
import re
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from rsi_core import forksafe  # noqa: E402
from rsi_core import io as rio  # noqa: E402
import variant_walk as VW  # noqa: E402  -- the carrier walk the synthesis seeds share with isa_forms
import viewerstore as VS  # noqa: E402  -- the viewer's schema store (a native schema's index)

# Semantics version: counts from different versions are not comparable. Bump
# when what counts as support changes. v2 added `.reuse` and `constant_post`
# carriers, excluded `emit:"never"` operands, made opcode/reserved pins a
# preference and judged coverage on modifier positions (`REUSE` alone moved
# ~230 variants per arch).
SEMANTICS_VERSION = 2

MAX_TOKENS = 12          # a request is a combination, not a corpus query
MAX_TOKEN_LEN = 64
_MAX_QUERY_CHARS = 4096  # a combination, not a corpus dump
MAX_SEEDS = 6            # confirm/synth seed candidates tried per variant
# Raws kept per (carrier, useful token subset): values printing the same subset
# differ in bits the query does not name, and only one may fit another
# carrier's window (8 was small enough to construct a miss).
MAX_CHOICES_PER_SUBSET = 64
_TEXT_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
# `?` belongs to the token: reserved spellings really print (`LEA.???0.X`).
_DOTTED_TOKEN_RE = re.compile(r"\.([A-Za-z0-9_?]+)")
# A decimal immediate is not a modifier (`FADD R0, 0.5` must not offer `5`);
# the lookbehind keeps `R0.64`.
_FLOAT_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?")
_SUPPRESSED_RE = re.compile(r"^(?:INVALID\d*|UNKNOWN\d*|\?.*)$")

# A dirty choice prints a reserved spelling (INVALID7, UNKNOWN2, ???0).
# `clean_only=True` mirrors the viewer's clean-only filter (app.js
# modcomboChoiceIsClean). Off by default; the parity fixtures replay with it off.
_PLACEHOLDER_TOKEN_RE = re.compile(r"^(?:INVALID\d*|UNKNOWN\d*|\?+.*)$")


def choice_is_clean(ch) -> bool:
    """False when any token the choice prints is a reserved spelling."""
    return not any(_PLACEHOLDER_TOKEN_RE.match(t) for t in (ch.tokens or ()))


# ---- token vocabulary ---------------------------------------------------------

def normalize(mods) -> tuple[str, ...]:
    """Query text -> the canonical token tuple: split on ',', '.', whitespace
    and ':', uppercased, deduped and sorted, so `E.128.STRONG.SYS` and
    `['e', '128.strong', 'sys']` both give `('128', 'E', 'STRONG', 'SYS')`."""
    if isinstance(mods, str):
        raw = [mods]
    elif isinstance(mods, (list, tuple, set, frozenset)):
        raw = list(mods)
    else:
        # a scalar is a malformed request: stringify and let check_tokens refuse it
        raw = [] if mods is None else [mods]
    out: list[str] = []
    seen: set[str] = set()          # the membership test was O(n) per token,
    for chunk in raw:               # so a pathological query was quadratic
        text = str(chunk)[:_MAX_QUERY_CHARS].strip().upper()
        for tok in re.split(r"[,.\s:]+", text):
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
                if len(out) > MAX_TOKENS:      # refusal is `check_tokens`'s
                    return tuple(sorted(out))  # job; stop growing the list
    return tuple(sorted(out))


def check_tokens(toks) -> str | None:
    """Refusal reason for a token list, or None. Fail-closed and specific."""
    if not toks:
        return "no modifier tokens given"
    if len(toks) > MAX_TOKENS:
        return (f"{len(toks)} tokens requested; the combination search accepts "
                f"at most {MAX_TOKENS}")
    for t in toks:
        if len(t) > MAX_TOKEN_LEN:
            return f"token {t[:16]!r}… is longer than {MAX_TOKEN_LEN} chars"
    return None


def text_tokens(text: str) -> set[str]:
    """Every token-boundary word of a rendered line, mnemonic and operands
    included: `LDG.E.128.STRONG.SYS R2, [R4] ;` -> {LDG,E,128,STRONG,SYS,R2,R4}."""
    return {m.group(0).upper() for m in _TEXT_TOKEN_RE.finditer(text or "")}


def modifier_tokens(text: str) -> set[str]:
    """Only what was printed in a modifier position: every dotted component.
    The whole line would let `ADD` match a mnemonic or `RZ` a register. `?` is
    part of a token, since reserved spellings really print (`LEA.???0.X`)."""
    stripped = _FLOAT_LITERAL_RE.sub(" ", text or "")
    return {m.group(1).upper() for m in _DOTTED_TOKEN_RE.finditer(stripped)}


def _suppressed(tok: str) -> bool:
    """Mirror of decoder.rs `is_suppressed_mod_value` (schema_decode.SUPPRESSED_MOD_VALUES)."""
    return bool(tok) and bool(_SUPPRESSED_RE.match(tok))


def _value_tokens(name: str, *, faithful: bool, compound: bool,
                  per_component: bool = True) -> tuple[str, ...]:
    """Searchable tokens of one declared modifier value, with decoder semantics.

    `compound:true` only marks render identity: `BF16_V2.FTZ.SAT` still prints
    three dotted components, so the tokens are always the printed components.
    The decoder tests the whole name for suppression before splitting, so a
    non-faithful `???0.X` renders nothing. `per_component` suppression is
    instruction-only (decoder.rs ~2414); the operand paths push the surviving
    name verbatim, so `X.INVALID7` on an operand prints `.X.INVALID7`."""
    if not name:
        return ()
    if not faithful and _suppressed(name):
        return ()                      # whole-name gate, before the split
    if compound or not per_component:
        return tuple(p.upper() for p in name.split(".") if p)
    out = []
    for part in name.split("."):
        if not part:
            continue
        if not faithful and _suppressed(part):
            continue
        out.append(part.upper())
    return tuple(out)


def _windows(rec: dict) -> tuple[tuple[int, int], ...]:
    """`bits: [[s,l],…]` wins, else `start`/`len` (variant_walk.group_windows, tupled)."""
    bits = rec.get("bits")
    if bits:
        return tuple((int(s), int(l)) for s, l in bits)
    if rec.get("start") is None or rec.get("len") is None:
        return ()
    return ((int(rec["start"]), int(rec["len"])),)


# ---- carriers -------------------------------------------------------------------

class Choice:
    """One selectable state of a carrier: what it writes, what it prints."""
    __slots__ = ("value", "name", "tokens", "writes", "when")

    def __init__(self, value, name, tokens, writes, when=None):
        self.value = value                    # raw field value (None for flags-off)
        self.name = name                      # declared spelling
        self.tokens = tuple(tokens)           # rendered tokens (upper)
        self.writes = tuple(writes)           # ((windows, value), …)
        self.when = when                      # render precondition, if any

    def as_dict(self) -> dict:
        d = {"value": self.value, "name": self.name, "tokens": list(self.tokens)}
        if self.when is not None:
            d["when"] = self.when
        return d


class Carrier:
    """One exclusive modifier slot of a variant (see the module docstring)."""
    __slots__ = ("kind", "label", "where", "bits", "choices", "note",
                 "verbatim", "all_tokens")

    def __init__(self, kind, label, where, bits, choices, note=None,
                 verbatim=False):
        self.kind = kind                      # group|flag|constant|conditional
        self.label = label
        self.where = where                    # instruction|operand N|sub N.M
        self.bits = tuple(bits)
        self.choices = list(choices)
        self.note = note
        # every token this carrier can print, for an O(1) skip: joint heads
        # declare up to 65,536 values (sm_103a 3995.SUST_R_R_UR)
        self.all_tokens = frozenset(t for ch in self.choices for t in ch.tokens)
        # printed verbatim (faithful/compound groups, constant_modifiers), so it
        # may supply reserved-looking tokens: `LDG.E.INVALID7.U8` is a gold render
        self.verbatim = bool(verbatim)

    def as_dict(self) -> dict:
        d = {"kind": self.kind, "label": self.label, "where": self.where,
             "bits": [list(b) for b in self.bits]}
        if self.note:
            d["note"] = self.note
        if self.verbatim:
            d["verbatim"] = True
        return d

    # ---- what the lab and suggest read of the choices. They ask here and never walk `choices`,
    # ---- so a TableCarrier answers each from its table in the file.

    def gate(self, when) -> None:
        """Give every choice without a render precondition its operand's."""
        for ch in self.choices:
            if ch.when is None:
                ch.when = when

    def suppliers(self, remaining, clean_only: bool = False) -> list:
        """What solve_variant tries: [(a subset of the tokens `remaining`, the choices that print
        exactly that much of it, the fewest tokens then the lowest raw first, at most
        MAX_CHOICES_PER_SUBSET)], the largest subset first."""
        by_sub: dict[frozenset, list[Choice]] = {}
        for ch in self.choices:
            if clean_only and not choice_is_clean(ch):
                continue
            sub = frozenset(ch.tokens) & remaining
            if sub:
                by_sub.setdefault(sub, []).append(ch)
        return [(sub, sorted(chs, key=lambda ch: (len(ch.tokens), ch.value or 0))
                 [:MAX_CHOICES_PER_SUBSET])
                for sub, chs in sorted(by_sub.items(), key=lambda kv: (-len(kv[0]), sorted(kv[0])))]

    def quiet(self) -> int | None:
        """The raw of the choice that silences a group: one that prints nothing, an unnamed one
        before a clean named one the decoder hides (IMAD's signed type prints no .S32)."""
        ch = next((ch for ch in self.choices if not ch.tokens and not ch.name), None) or next(
            (ch for ch in self.choices if not ch.tokens and choice_is_clean(ch)), None)
        return None if ch is None else ch.value

    def first_unlisted(self) -> int | None:
        """The smallest value of a group's field that no choice names."""
        named = {ch.value for ch in self.choices}
        return next((x for x in range(1 << min(_width(self.bits), 16)) if x not in named), None)

    def spellings(self):
        """(TOKEN, its spelling as printed) for each token the choices print, once, in the order
        the choices first print them."""
        seen: set[str] = set()
        for ch in self.choices:
            spelled = {p.upper(): p for p in str(ch.name or "").split(".") if p}
            for t in ch.tokens:
                if t.upper() not in seen:
                    seen.add(t.upper())
                    yield t.upper(), spelled.get(t.upper(), t)

    def named(self, raw) -> list:
        """The choices whose value is `raw`."""
        return [ch for ch in self.choices if ch.value == raw]

    def whens(self, token: str) -> list:
        """The render preconditions of the choices that print `token`, each one once."""
        out: list = []
        for ch in self.choices:
            if token in ch.tokens and not any(ch.when is w for w in out):
                out.append(ch.when)
        return out

    def printed_with(self, tokens) -> set:
        """Every token of the choices that print all of `tokens` (upper case)."""
        want = {t.upper() for t in tokens}
        out: set[str] = set()
        for ch in self.choices:
            printed = {t.upper() for t in ch.tokens}
            if want <= printed:
                out |= printed
        return out

    def naming(self, toks) -> dict:
        """What explain_unsat tells of the choices that print any of `toks`: the most of `toks`
        one of them prints (`best`), their distinct names (the `first` 24 in order, their `total`
        and the `sha` of them all, which is equal for two carriers exactly when their names are),
        and how many distinct names the carrier has (`values_total`)."""
        toks = set(toks)
        names = list(dict.fromkeys(ch.name for ch in self.choices
                                   if ch.name and (set(ch.tokens) & toks)))
        return {"best": max((len(set(ch.tokens) & toks) for ch in self.choices), default=0),
                "first": names[:24], "total": len(names), "sha": _names_sha(names),
                "values_total": len({ch.name for ch in self.choices if ch.name})}


def _width(bits) -> int:
    return sum(ln for _st, ln in bits)


def _names_sha(names) -> str:
    """sha256 of a set of names, each written `<length>:<name>` in sorted order (lib.rs table_json
    writes the same of a table's)."""
    return hashlib.sha256("".join(f"{len(n)}:{n}" for n in sorted(set(names))).encode()).hexdigest()


def _group_choices(values, wins, when, **how) -> list[Choice]:
    """A value table's choices, by raw. `how` is _value_tokens' reading of the group."""
    return [Choice(int(raw), str(name), _value_tokens(str(name), **how), ((wins, int(raw)),), when)
            for raw, name in sorted(values.items(), key=lambda kv: int(kv[0]))]


def _reading(x):
    """`x` with each Choice as the tuple of what it holds and each set sorted, so that two
    readings of a carrier compare equal when they say the same."""
    if isinstance(x, Choice):
        return ("choice", x.value, x.name, x.tokens, x.writes, x.when)
    if isinstance(x, (list, tuple)):
        return [_reading(y) for y in x]
    if isinstance(x, (set, frozenset)):
        return sorted(x)
    if isinstance(x, dict):
        return {k: _reading(y) for k, y in x.items()}
    return x


def standing(c: Carrier) -> dict:
    """What a carrier answers without being given tokens, as plain data: a TableCarrier reads all
    of it once, as it is made."""
    spelled: dict[str, str] = {}
    for token, spelling in c.spellings():
        spelled.setdefault(token, spelling)
    return {"tokens": sorted(c.all_tokens), "quiet": c.quiet(), "unlisted": c.first_unlisted(),
            "spellings": list(spelled.items())}


# One request at a time holds something of a native schema whole in Python: a variant, while a
# confirmed page works on one hit (_hit_words, and confirm's render of a word) and throughout a
# synthesis (synthesize), or a table the library refuses (TableCarrier). So what the requests of
# the native lab indexes hold beyond the indexes stays one variant's worth, whatever their number,
# and that is the room viewer/server/memory.py keeps reserved for them (NATIVE_LAB_PAGES). Pages
# at once lose little by taking turns, because a page spends most of its time in this process's
# own Python, which runs one thread at a time anyway; a turn also covers the hit's calls to its
# engine, and a synthesis's to nvdisasm, so a slow one holds the others up for that long.
# Re-entrant, since a hit's solve may read a refused table. Never taken under _INDEX_LOCK: a turn
# may wait for that lock (an engine start under memory pressure drops an index,
# modcombo.invalidate), so an index build reads a refused table without a turn (_group_carrier).
# forksafe keeps the lock free in a forked child.
_WHOLE = forksafe.fresh(threading.RLock())


class TableCarrier(Carrier):
    """A group carrier over a value table left in the schema file (viewerstore.Table): one of the
    few tables that hold nearly all of a schema's values (viewerstore.TABLE_MIN). It holds no
    Choice. Each of Carrier's readings is one scan of the table by the library (lib.rs
    table_json), which gives the few values the question is about; under the shadow modes each is
    held to the same reading of plain(). A request the library refuses is answered by plain(),
    which reads the whole table and keeps none of it, one request at a time (_WHOLE)."""
    __slots__ = ("table", "how", "when", "_first")

    def __init__(self, table, how: dict, first: dict, label, where, bits, when, note, verbatim):
        self.kind, self.label, self.where, self.bits = "group", label, where, tuple(bits)
        self.note, self.verbatim = note, bool(verbatim)
        self.table, self.how, self.when = table, how, when
        self._first = first      # the scan it was made from: the answers no token changes
        self.all_tokens = frozenset(t for t, _spelling in first["vocab"])
        VS.shadowed("table carrier " + label, lambda: standing(self),
                    lambda: standing(self.plain()))

    def plain(self) -> Carrier:
        """This carrier holding every value as a Choice, as _group_carrier makes one of a table it
        was given whole. Not kept."""
        choices = _group_choices(self.table.plain(), self.bits, self.when, **self.how)
        return Carrier(self.kind, self.label, self.where, self.bits, choices,
                       note=self.note, verbatim=self.verbatim)

    def _choice(self, raw: int, name: str) -> Choice:
        return Choice(raw, name, _value_tokens(name, **self.how), ((self.bits, raw),), self.when)

    def _scan(self, read, python, **ask):
        """read(the library's scan of the table for `ask`), or python(plain()) when the library
        refuses the request."""
        got = self.table.scan(**self.how, **ask)
        if got is None:
            with _WHOLE:
                return python(self.plain())
        out = read(got)
        VS.shadowed("table carrier " + self.label, lambda: _reading(out),
                    lambda: _reading(python(self.plain())))
        return out

    def gate(self, when) -> None:
        if self.when is None:
            self.when = when

    def suppliers(self, remaining, clean_only: bool = False) -> list:
        def read(got):
            subs = [(frozenset(sub), [self._choice(raw, name) for raw, name in top])
                    for sub, top, _printed in got["subsets"]]
            return sorted(subs, key=lambda kv: (-len(kv[0]), sorted(kv[0])))
        return self._scan(read, lambda c: c.suppliers(remaining, clean_only),
                          want=sorted(self.all_tokens & remaining), clean_only=bool(clean_only),
                          top=MAX_CHOICES_PER_SUBSET)

    def quiet(self) -> int | None:
        return self._first["quiet"]

    def first_unlisted(self) -> int | None:
        return self._first["unlisted"]

    def spellings(self):
        return iter([tuple(pair) for pair in self._first["vocab"]])

    def named(self, raw) -> list:
        return self._scan(lambda got: [] if got["got"] is None else [self._choice(raw, got["got"])],
                          lambda c: c.named(raw), get=raw)

    def whens(self, token: str) -> list:
        return [self.when] if token in self.all_tokens else []

    def printed_with(self, tokens) -> set:
        want = sorted({t.upper() for t in tokens})
        if not want:
            return set(self.all_tokens)     # every choice prints all of no tokens

        def read(got):
            return {t for sub, _top, printed in got["subsets"] if len(sub) == len(want)
                    for t in printed}
        return self._scan(read, lambda c: c.printed_with(tokens), want=want, printed=True)

    def naming(self, toks) -> dict:
        def read(got):
            return {"best": got["best"], **got["naming"], "values_total": got["names"]}
        return self._scan(read, lambda c: c.naming(toks), want=sorted(set(toks)), naming=True)


# Operand flags nvdisasm prints as punctuation (|R|, -R, !P, ~R), never as a
# dotted token (decoder.rs pre_modifier_wrap): they advertise no token.
_PRE_MODIFIER_FLAGS = frozenset(("cABS", "cNEG", "cNOT", "cINV"))


def _group_carrier(g: dict, label: str, where: str,
                   per_component: bool = True) -> Carrier | None:
    wins = _windows(g)
    if not wins:
        return None
    how = {"faithful": bool(g.get("faithful")), "compound": bool(g.get("compound")),
           "per_component": per_component}
    when = g.get("emit_when")
    gid = g.get("role") or g.get("id")
    lbl = str(f"{label}:{gid}" if gid not in (None, "") else label)
    note = "emit_when-gated" if when else None
    verbatim = how["faithful"] or how["compound"]
    values = g.get("values") or {}
    if isinstance(values, VS.Table):
        first = values.scan(**how, width=_width(wins), vocab=True)
        if first is None:
            # a table the library refuses: Python reads it whole here and at each later reading,
            # and the index keeps none of it, so the index's admission holds for it too. Here the
            # read is the build's, one at a time under the index lock and inside the build's own
            # admission, and it takes no turn (_WHOLE), which a build must never wait for
            told = standing(Carrier("group", lbl, where, wins, _group_choices(
                values.plain(), wins, when, **how), note=note, verbatim=verbatim))
            first = {"vocab": [list(pair) for pair in told["spellings"]],
                     "quiet": told["quiet"], "unlisted": told["unlisted"]}
        return TableCarrier(values, how, first, lbl, where, wins, when, note, verbatim)
    choices = _group_choices(values, wins, when, **how)
    if not choices:
        return None
    return Carrier("group", lbl, where, wins, choices, note=note, verbatim=verbatim)


def _flag_carrier(f: dict, where: str, *, operand_level: bool) -> Carrier | None:
    """A single-bit named flag, or the multi-bit `bits`+`values` selector.
    `operand_level` matters: the instruction loop honours `status:"ignored"`
    and prints names verbatim, while the operand loop ignores status, knows the
    selector, and prints the four pre-modifier names as punctuation."""
    if not operand_level and f.get("status") == "ignored":
        return None
    if operand_level and f.get("bits") and f.get("values"):
        # the decoder prints the mapped token with no suppression: faithful
        g = dict(f)
        g["faithful"] = True
        return _group_carrier(g, "sel", where, per_component=False)
    name = f.get("name")
    if not name:
        return None
    bit = f.get("bit")
    if bit is None:
        bit = 0                        # decoder.rs: `unwrap_or(0)`
    wins = ((int(bit), 1),)
    on_writes = [(wins, 1)]
    gate = []
    b = f.get("when_bit_set")
    if isinstance(b, int) and not isinstance(b, bool):
        on_writes.append((((int(b), 1),), 1))
        gate.append(f"bit {b} set")
    b = f.get("when_bit_clear")
    if isinstance(b, int) and not isinstance(b, bool):
        on_writes.append((((int(b), 1),), 0))
        gate.append(f"bit {b} clear")
    punct = operand_level and str(name) in _PRE_MODIFIER_FLAGS
    # a dotted flag name prints as its parts, so both spellings are searchable
    toks: tuple[str, ...] = ()
    if not punct:
        parts = [str(name)] + (str(name).split(".") if "." in str(name) else [])
        toks = tuple(dict.fromkeys(p.upper() for p in parts if p))
    note = None
    if punct:
        note = "renders as punctuation, not a dotted token"
    elif gate:
        note = "renders only when " + " and ".join(gate)
    # flag names are never suppressed, so a flag can print `???1` (sm_103a UPRMT)
    return Carrier("flag", f"flag:{name}", where, wins,
                   [Choice(0, "", (), ((wins, 0),)),
                    Choice(1, str(name), toks, tuple(on_writes))],
                   note=note, verbatim=True)


def carriers(v: dict) -> list[Carrier]:
    """THE six-carrier walk. Declaration order; deterministic."""
    out: list[Carrier] = []
    for g in v.get("modifier_groups") or []:
        c = _group_carrier(g, "grp", "instruction")
        if c:
            out.append(c)
    for f in v.get("flags") or []:
        c = _flag_carrier(f, "instruction", operand_level=False)
        if c:
            out.append(c)
    const = [str(t) for t in (v.get("constant_modifiers") or []) if str(t)]
    if const:
        toks: list[str] = []
        for t in const:
            # a constant prints verbatim, a dotted one as its parts too
            for part in ([t] if "." not in t else [t] + t.split(".")):
                if part and part.upper() not in toks:
                    toks.append(part.upper())
        out.append(Carrier("constant", "constant_modifiers", "instruction", (),
                           [Choice(None, ".".join(const), toks, ())],
                           verbatim=True))
    for cm in v.get("conditional_modifiers") or []:
        tok = str(cm.get("token") or "")
        if not tok:
            continue
        toks = tuple(p.upper() for p in tok.split(".")
                     if p and not _suppressed(p))
        if not toks:
            continue
        out.append(Carrier("conditional", f"cond:{tok}", "instruction", (),
                           [Choice(None, tok, toks, (), cm.get("when"))],
                           note=(cm.get("role") or "conditional")))
    for o in v.get("operands") or []:
        oi = o.get("index")
        where = f"operand {oi}"
        op_when = o.get("emit_when") or o.get("emit_force_when")
        if o.get("emit") == "never" and not o.get("emit_force_when"):
            # the operand cannot render, so nothing attached to it can
            # (decoder.rs `operand_when_verdict` -> Some(false))
            continue
        c = _group_carrier(o.get("modifier_group") or {}, "opgrp", where,
                           per_component=False)
        if c:
            out.append(c)
        for g in o.get("extra_modifier_groups") or []:
            c = _group_carrier(g, "opgrp+", where, per_component=False)
            if c:
                out.append(c)
        for f in o.get("flags") or []:
            c = _flag_carrier(f, where, operand_level=True)
            if c:
                out.append(c)
        out.extend(_reuse_carrier(v, o, where))
        if op_when is not None:
            # attached carriers inherit the operand's condition as metadata
            for c in out:
                if c.where == where or c.where.startswith(f"sub {oi}."):
                    c.gate(op_when)
                    if not c.note:
                        c.note = "operand is conditionally emitted"
        for tok in o.get("constant_post") or []:
            c = _constant_post_carrier(tok, where)
            if c:
                out.append(c)
        for si, sub in enumerate(o.get("sub_operands") or []):
            swhere = f"sub {oi}.{si}"
            c = _group_carrier(sub.get("modifier_group") or {}, "subgrp",
                               swhere, per_component=False)
            if c:
                out.append(c)
            for g in sub.get("extra_modifier_groups") or []:
                c = _group_carrier(g, "subgrp+", swhere, per_component=False)
                if c:
                    out.append(c)
            for f in sub.get("flags") or []:
                c = _flag_carrier(f, swhere, operand_level=True)
                if c:
                    out.append(c)
            for tok in sub.get("constant_post") or []:
                c = _constant_post_carrier(tok, swhere)
                if c:
                    out.append(c)
    return out


def _constant_post_carrier(tok, where: str) -> Carrier | None:
    """An always-printed per-operand post-modifier (PLOP3's `.SIGN`); the whole
    string and its dotted parts are searchable."""
    t = str(tok or "")
    if not t:
        return None
    parts = [t] + (t.split(".") if "." in t else [])
    toks = tuple(dict.fromkeys(x.upper() for x in parts if x))
    return Carrier("constant", f"constant_post:{t}", where, (),
                   [Choice(None, t, toks, ())], verbatim=True)


def _reuse_carrier(v: dict, o: dict, where: str):
    """`.reuse`: the operand's `reuse_bit` gated by the variant's
    `reuse_gate_bit` (decoder.rs `reuse_active`; sm_103a bit 109), so both bits
    are written. 3,285 operands declare reuse_bit across the shipped schemas."""
    rb = o.get("reuse_bit")
    if not isinstance(rb, int) or isinstance(rb, bool):
        return ()
    wins = ((int(rb), 1),)
    on = [(wins, 1)]
    gate = v.get("reuse_gate_bit")
    note = None
    if isinstance(gate, int) and not isinstance(gate, bool):
        on.append((((int(gate), 1),), 1))
        note = f"also needs the variant reuse gate at bit {gate}"
    return (Carrier("flag", "reuse", where, wins,
                    [Choice(0, "", (), ((wins, 0),)),
                     Choice(1, "reuse", ("REUSE",), tuple(on))],
                    note=note, verbatim=True),)


# ---- support index (token -> variants), lazy per schema identity ---------------

def _two_valued(x):
    """A slim variant with a table of two values in the place of each Table, for variant_pins.
    variant_walk.variant_fixed_groups asks of a group's values only whether there is exactly one,
    and a Table has viewerstore.TABLE_MIN or more (at least two), each key its int's own text
    (viewerstore.slim)."""
    if isinstance(x, VS.Table):
        return {"0": "", "1": ""}
    if isinstance(x, dict):
        return {k: _two_valued(y) for k, y in x.items()}
    if isinstance(x, list):
        return [_two_valued(y) for y in x]
    return x


def _witness_search():
    """witness_search, or None where it does not import: the lab's witness search is optional
    (seed_ics)."""
    try:
        import witness_search as WS
    except Exception:
        return None
    return WS


class SupportIndex:
    """Prefilter + carrier cache for one schema object: a few thousand
    (token, vk) pairs and every variant's carriers, pins, fixed groups and ins_key, so no
    sidecar to go stale. A native schema's variants (viewerstore) are read slim,
    one at a time: a large value table stays in the file (TableCarrier), and
    the index holds a Choice only for the small ones."""

    def __init__(self, schema: dict):
        t0 = time.time()
        self.schema = schema
        self.by_token: dict[str, set[str]] = {}
        self.carriers: dict[str, list[Carrier]] = {}
        self.pins: dict[str, tuple] = {}
        self.fixed: dict[str, "tuple | None"] = {}
        self.ins_key: dict[str, str] = {}
        self.base: dict[str, str] = {}
        variants = schema.get("variants") or {}
        self.native = native = VS.is_native(variants)    # memory.py keeps room for its pages
        # A native schema's first witness search would parse every variant again for its routing
        # table (0.4 s on sm_89), so this pass builds it. Where it cannot, the search still does.
        WS = _witness_search() if native else None
        routing = {} if WS is not None else None
        for vk in variants:
            v = VS.slim(variants, vk) if native else variants[vk]
            if routing is not None:
                try:
                    routing = WS.routing_seen(routing, v)
                except Exception:
                    routing = None
            cs = carriers(v)
            self.carriers[vk] = cs
            light = _two_valued(v) if native else v
            self.fixed[vk] = _fixed_groups(light)
            self.pins[vk] = variant_pins(light, self.fixed[vk])
            self.ins_key[vk] = v.get("ins_key") or ""
            self.base[vk] = str(v.get("base_name") or "")
            for c in cs:
                for t in c.all_tokens:
                    self.by_token.setdefault(t, set()).add(vk)
        if routing is not None:
            WS.keep_scoreboard_routing(schema, routing)
        self.by_base: dict[str, list[str]] = {}
        for vk, b in self.base.items():
            self.by_base.setdefault(b.upper(), []).append(vk)
        self.build_seconds = round(time.time() - t0, 3)
        self.variants = len(variants)
        self.pairs = sum(len(s) for s in self.by_token.values())

    def candidates(self, toks, *, mnemonic: str | None = None,
                   vk: str | None = None) -> list[str]:
        if vk is not None:
            return [vk] if vk in self.carriers else []
        sets = [self.by_token.get(t) or set() for t in toks]
        if not sets or any(not s for s in sets):
            return []
        out = set(min(sets, key=len))
        for s in sets:
            out &= s
        if mnemonic:
            out &= set(self.by_base.get(mnemonic.strip().upper(), ()))
        return sorted(out)

    def stats(self) -> dict:
        return {"variants": self.variants, "tokens": len(self.by_token),
                "token_variant_pairs": self.pairs,
                "build_seconds": self.build_seconds,
                "semantics_version": SEMANTICS_VERSION}


_INDEX_CACHE: dict[int, tuple[tuple, SupportIndex]] = {}
_INDEX_LOCK = threading.Lock()


def schema_key(schema: dict) -> tuple:
    """Memo identity of a schema object: (id, variant count, last key) as
    schema_decode uses, plus the stamped sha when present."""
    var = schema.get("variants") or {}
    meta = schema.get("_meta") or {}
    return (len(var), next(reversed(var)) if var else None,
            str(meta.get("schema_sha256") or ""), id(var))


def support_index(schema: dict) -> SupportIndex:
    """Memoized `SupportIndex` for `schema` (rebuilt when the object changes). The index holds the
    schema it was built from, so an id in the memo is never reused by another object."""
    with _INDEX_LOCK:
        hit = _INDEX_CACHE.get(id(schema))
        key = schema_key(schema)
        if hit is not None and hit[0] == key and hit[1].schema is schema:
            return hit[1]
        idx = SupportIndex(schema)
        _INDEX_CACHE[id(schema)] = (key, idx)
        return idx


def indexed(schema: dict) -> bool:
    """Whether support_index(schema) is built, so it answers without building."""
    with _INDEX_LOCK:
        hit = _INDEX_CACHE.get(id(schema))
        return hit is not None and hit[0] == schema_key(schema) and hit[1].schema is schema


def invalidate(schema: dict) -> bool:
    """Forget `schema`'s index: whether one was built for it. The index is freed after the lock."""
    with _INDEX_LOCK:
        hit = _INDEX_CACHE.pop(id(schema), None)
    return hit is not None and hit[1].schema is schema


# ---- the solver -------------------------------------------------------------------

def _read(ic: int, wins) -> int:
    out = 0
    off = 0
    for st, ln in wins:
        out |= ((ic >> st) & ((1 << ln) - 1)) << off
        off += ln
    return out


def _write(ic: int, wins, value: int) -> int:
    off = 0
    for st, ln in wins:
        mask = (1 << ln) - 1
        ic = (ic & ~(mask << st)) | (((value >> off) & mask) << st)
        off += ln
    return ic


def apply_writes(ic: int, picks) -> int:
    """Write every picked choice into `ic` (declaration order)."""
    for _c, ch in picks:
        for wins, val in ch.writes:
            ic = _write(ic, wins, val)
    return ic


def _fixed_groups(v: dict) -> "tuple | None":
    """variant_walk.variant_fixed_groups(v), the groups with exactly one value, each (windows,
    value); None for a variant that does not walk (a fixture's), so its readers ask again and fail
    as they did. The index keeps them per variant: the walk copies every value table."""
    try:
        return tuple(VW.variant_fixed_groups(v))
    except Exception:
        return None


def variant_pins(v: dict, fixed=None) -> tuple[tuple[tuple[tuple[int, int], ...], int], ...]:
    """Fields an assignment should not disturb: opcode parts and reserved bits.

    A preference, not a veto: the resolver ranks reserved violations as a
    penalty, and of the rows a hard pin removed for `E,128,STRONG,SYS` on
    sm_75/80/89, 4 of 10 still routed to themselves. The router demotes the
    really broken ones."""
    pins: list[tuple[tuple[tuple[int, int], ...], int]] = []
    parts = v.get("opcode_parts") or ([v["opcode"]] if v.get("opcode") else [])
    for p in parts:
        if "value" in p and p.get("len"):
            pins.append((((int(p.get("start", 0)), int(p["len"])),),
                         int(p["value"])))
    for rb in v.get("reserved_bits") or []:
        if rb.get("len"):
            pins.append((((int(rb.get("start", 0)), int(rb["len"])),),
                         int(rb.get("value", 0))))
    # single-value groups are identity too: the seed writes them and a clobber changes what the
    # word IS
    try:
        for wins, val in (VW.variant_fixed_groups(v) if fixed is None else fixed):
            if wins:
                pins.append((tuple((int(a), int(b)) for a, b in wins), int(val)))
    except Exception:          # a fixture variant need not be walkable
        pass
    return tuple(pins)


def _readback_ok(ic: int, picks, pins=()) -> bool:
    """Every picked choice (and pin) still reads back: carriers share bits, and
    support that cannot be encoded as one word is not support."""
    for _c, ch in picks:
        for wins, val in ch.writes:
            if _read(ic, wins) != val:
                return False
    for wins, val in pins:
        if _read(ic, wins) != val:
            return False
    return True


class Assignment:
    """A witnessed way for one variant to print the requested tokens."""
    __slots__ = ("picks", "free", "conditional", "supplies", "extra",
                 "clobbers")

    def __init__(self, picks, free, conditional, supplies, extra):
        # the only assignment found disturbs a pin: reported, left to the router
        self.clobbers = False
        self.picks = picks               # [(Carrier, Choice)] written
        self.free = free                  # [(Carrier, Choice)] always-on
        self.conditional = conditional    # [(Carrier, Choice)] when-gated
        self.supplies = supplies          # {token: carrier label}
        self.extra = extra                # tokens printed but not requested

    def rows(self) -> list[dict]:
        out = []
        for c, ch in list(self.free) + list(self.picks) + list(self.conditional):
            row = {"carrier": c.kind, "label": c.label, "where": c.where,
                   "bits": [list(b) for b in c.bits],
                   "raw": ch.value, "name": ch.name,
                   "supplies": sorted(t for t in ch.tokens
                                      if t in self.supplies)}
            if c.note:
                row["note"] = c.note
            if ch.when is not None:
                row["when"] = ch.when
            out.append(row)
        return out

    def as_dict(self) -> dict:
        d = {"rows": self.rows(), "extra_tokens": sorted(self.extra)}
        if self.clobbers:
            d["clobbers_variant_identity"] = True
        return d


def solve_variant(cs: list[Carrier], toks, *, base: int = 0, pins=(),
                  allow_conditional: bool = True,
                  clean_only: bool = False) -> Assignment | None:
    """An assignment of `cs` whose printed tokens cover `toks`, or None.

    Deterministic: carriers in declaration order, choices by (fewest extra
    tokens, lowest raw). With `pins`, a clobbering assignment is rejected.
    Completeness bounds, never false support: a `when`-gated supplier is only
    dropped wholesale on retry, and at most MAX_CHOICES_PER_SUBSET raws are kept
    per token subset."""
    want = frozenset(toks)
    if not want:
        return None
    for wins, val in pins:      # the pinned fields must BE in the scratch word
        base = _write(base, wins, val)   # before a clobber of them can be seen
    free: list[tuple[Carrier, Choice]] = []
    covered: set[str] = set()
    for c in cs:
        if c.kind == "constant":
            ch = c.choices[0]
            # a constant always prints, so a dirty one rules the variant out under clean-only
            if clean_only and not choice_is_clean(ch):
                return None
            if set(ch.tokens) & want:
                free.append((c, ch))
                covered |= set(ch.tokens) & want
    remaining = want - covered
    conditional: list[tuple[Carrier, Choice]] = []
    if remaining and allow_conditional:
        for c in cs:
            if c.kind == "conditional":
                ch = c.choices[0]
                if clean_only and not choice_is_clean(ch):
                    continue
                hit = set(ch.tokens) & remaining
                if hit:
                    conditional.append((c, ch))
                    remaining -= hit

    def finish(chosen) -> Assignment | None:
        """The one place an Assignment is built, so the early-out and the solved
        path agree on `extra_tokens` (LEA's constant prints `HI.SX32.X`)."""
        supplies: dict[str, str] = {}
        extra: set[str] = set()
        for c, ch in list(free) + list(conditional) + list(chosen):
            for t in ch.tokens:
                if t in want:
                    supplies.setdefault(t, c.label)
                else:
                    extra.add(t)
        if set(supplies) != want:
            return None
        return Assignment(list(chosen), free, conditional, supplies, extra)

    if not remaining:
        return finish([])

    # per carrier: its distinct useful token subsets, each with the raws that
    # realize it (kept for window-conflict retries)
    cand: list[tuple[Carrier, list[tuple[frozenset, list[Choice]]]]] = []
    for c in cs:
        if c.kind in ("constant", "conditional"):
            continue
        if not (c.all_tokens & remaining):
            continue                    # O(1) skip; see Carrier.all_tokens
        subs = c.suppliers(remaining, clean_only)
        if subs:
            cand.append((c, subs))
    if not cand:
        return None

    # Suffix reachability: prune a branch that can no longer cover what is left.
    suffix: list[frozenset] = [frozenset()] * (len(cand) + 1)
    acc: frozenset = frozenset()
    for i in range(len(cand) - 1, -1, -1):
        for s, _ in cand[i][1]:
            acc |= s
        suffix[i] = acc

    picks: list[tuple[Carrier, Choice]] = []

    def dfs(i: int, left: frozenset, ic: int) -> bool:
        if not left:
            return True
        if i >= len(cand) or not left <= suffix[i]:
            return False
        c, subs = cand[i]
        for sub, choices in subs:
            if not (sub & left):
                continue
            for ch in choices:
                nic = ic
                for wins, val in ch.writes:
                    nic = _write(nic, wins, val)
                picks.append((c, ch))
                if _readback_ok(nic, picks, pins) and dfs(i + 1, left - sub, nic):
                    return True
                picks.pop()
        return dfs(i + 1, left, ic)   # skip this carrier

    try:
        found = dfs(0, frozenset(remaining), base)
    finally:
        # dfs reaches itself through its closure, a cycle that would keep `cand` and its choices
        # alive until a full collection: cut it here
        dfs = None
    if not found:
        if allow_conditional and conditional:
            # the conditional shortcut may have taken a token an ordinary carrier could supply
            return solve_variant(cs, toks, base=base, pins=pins,
                                 allow_conditional=False,
                                 clean_only=clean_only)
        return None
    return finish(list(picks))


# ---- query ----------------------------------------------------------------------

def solve_for(idx: "SupportIndex", vk: str, toks, *,
              clean_only: bool = False) -> Assignment | None:
    """Solve one variant: a clean assignment first, a clobbering one only if
    none exists (`Assignment.clobbers` says which)."""
    return _solve(idx, vk, toks, clean_only)[0]


def _solve(idx: "SupportIndex", vk: str, toks, clean_only: bool = False) -> tuple:
    """(solve_for's Assignment, the carriers it solved over): the very objects its picks hold,
    which _quieted tells apart by identity."""
    got = idx.carriers.get(vk)
    cs = got or ()
    pins = idx.pins.get(vk, ())
    a = solve_variant(cs, toks, pins=pins, clean_only=clean_only)
    if a is None:
        a = solve_variant(cs, toks, clean_only=clean_only)
        if a is not None:
            a.clobbers = True
    return a, got


def _solved(idx: "SupportIndex", vk: str, toks, *, clean_only: bool = False,
            plain: bool = False, schema: dict | None = None, v: dict | None = None,
            ladder=None) -> tuple:
    """(the variant's assignment as plain data, Assignment.as_dict, or None when it does not
    solve; given `schema`, the variant `v` and its seed `ladder` (seed_ics), its candidate words,
    else None). With `plain` the assignment is the empty one (synthesize's bare head). Only plain
    data leaves, so a page of hits holds no Choice while its seed ladders walk."""
    if plain:
        a, cs = Assignment([], [], [], {}, []), idx.carriers.get(vk)
    else:
        a, cs = _solve(idx, vk, toks, clean_only)
    row = words = None
    if a is not None:
        row = a.as_dict()
        if ladder is not None:
            words = _candidate_words(schema, v, a, cs, ladder, idx.pins.get(vk, ()))
    return row, words


def query(schema: dict, mods, *, mnemonic: str | None = None,
          vk: str | None = None, index: SupportIndex | None = None) -> dict:
    """Which variants can emit `mods`? Pure schema; no encoding, no engine. A hit keeps its
    variant's key and its assignment's rows, never the Assignment (_solved); confirm solves a
    page's hits again."""
    toks = normalize(mods)
    bad = check_tokens(toks)
    if bad:
        return {"ok": False, "error": bad, "mods": list(toks)}
    idx = index or support_index(schema)
    cand = idx.candidates(toks, mnemonic=mnemonic, vk=vk)
    hits = []
    for k in cand:
        row = _solved(idx, k, toks)[0]
        if row is None:
            continue
        hits.append({"vk": k, "base": idx.base.get(k, ""),
                     "ins_key": idx.ins_key[k],
                     "verdict": "schema-only",
                     "assignment": row})
    hits.sort(key=lambda h: (h["base"], h["vk"]))
    scope_total = (1 if vk else
                   len(idx.by_base.get((mnemonic or "").strip().upper(), ()))
                   if mnemonic else idx.variants)
    return {"ok": True, "mods": list(toks),
            "counts": {"candidates_prefiltered": len(cand),
                       "schema_supported": len(hits),
                       "scope_variants": scope_total},
            "hits": hits, "semantics_version": SEMANTICS_VERSION}


# ---- encoding: seeds, confirmation, synthesis -----------------------------------

def _fixed_base(v: dict, fixed=None) -> int:
    """The variant's base word with its single-valued groups written; `fixed` are those groups when
    the caller has them (SupportIndex.fixed)."""
    ic = VW.base_ic(v)
    for wins, val in (VW.variant_fixed_groups(v) if fixed is None else fixed):
        ic = _write(ic, wins, val)
    return ic


def seed_ics(schema: dict, vk: str, v: dict, *, deep: bool = True,
             extra=(), fixed=None) -> list[tuple[int, str]]:
    """Seed words for synthesis, best first: (ic, source).

    `extra` are caller-vouched words (the certified witness of `vk`), tried
    first: some variants route only with a field no carrier writes (an LDGMC
    variant needs STRONG.SYS at bits 78/80). `variant_walk.base_ic` alone is not
    enough: its all-zero operands are shared with operand-shape siblings (6 of 29
    candidates for `E,128,STRONG,SYS` misroute on sm_100a), so the variant-unique
    witness path comes first, then the schema default, then a bounded witness
    search (witness_search.py). The caller validates every candidate."""
    import witness_contract as WC
    out: list[tuple[int, str]] = []
    seen: set[int] = set()

    def add(ic, src):
        ic = int(ic) & ((1 << 128) - 1)
        if ic not in seen:
            seen.add(ic)
            out.append((ic, src))

    for ic in extra:
        add(ic, "given")
    try:
        add(WC.build_witness_ic(v), "witness-contract")
    except Exception:
        pass
    add(_fixed_base(v, fixed), "schema-default")
    if deep:
        try:
            import witness_search as WS
            res = WS.search_witness_candidates(schema, vk, seeds=list(seen))
            for ic in res.witnesses[:MAX_SEEDS]:
                add(ic, "witness-search")
        except Exception:
            pass
    return out[:MAX_SEEDS]


def _quieted(ic: int, v: dict, cs: list[Carrier], picks) -> int:
    """Silence every carrier the assignment does not need, so the example shows
    which tokens the search produced (not the seed's `.EF` default). A candidate
    like any other: routed and rendered, with the unsilenced word behind it."""
    picked = {id(c) for c, _ in picks}
    for c in cs:
        if id(c) in picked:
            continue
        if c.kind == "flag":
            ic = _write(ic, c.bits, 0)
        elif c.kind == "group":
            # a value that prints nothing (Carrier.quiet), else a value the table leaves
            # out, which also prints nothing (decoder.rs active_group_token): the 13.5
            # schemas leave LDG's default cache policy (84..86 = 1) out, where 13.4
            # named it ""
            raw = c.quiet()
            if raw is None:
                raw = c.first_unlisted()
            if raw is not None:
                ic = _write(ic, c.bits, raw)
    pred = v.get("predicate")
    if pred and pred.get("len"):
        ln = int(pred["len"])       # PT: nvdisasm elides it (variant_walk.base_ic)
        ic = _write(ic, [(int(pred["start"]), ln)],
                    7 if ln >= 3 else (1 << ln) - 1)
    return ic


def _ctrl_repair(schema: dict, ic: int, picks) -> tuple[int, bool]:
    """Legal control encoding when the assignment touched the control window.

    `.reuse` is gated by bit 109 on sm_103a, which is also the yield bit, and
    yield with stall 0 is illegal: 152 of 156 oracle-illegal rows in the random
    sweep were that. Only then is the smallest legal stall set; other words keep
    their bytes."""
    cc = schema.get("control_code") or {}
    fields = cc.get("fields") or {}
    if not fields and "start" in cc:
        # promoted gen1 schemas declare only the window: the fields are canonical
        from ctrl_layout import CTRL_FIELDS
        fields = {"stall": CTRL_FIELDS["stall"], "y": CTRL_FIELDS["yield"]}
    stall = fields.get("stall")
    if not stall:
        return ic, False
    pos = int(cc.get("pos", cc.get("start", 105)))
    end = pos + int(cc.get("width", cc.get("len", 0)) or 0)
    if end <= pos:
        return ic, False
    # an intersection: a choice at [104,6] reaches into the window
    touched = any(st < end and st + ln > pos
                  for _c, ch in picks for wins, _v in ch.writes
                  for st, ln in wins)
    if not touched:
        return ic, False
    st0, stl = int(stall[0]), int(stall[1])
    if _read(ic, [(st0, stl)]) != 0:
        return ic, False
    y = fields.get("y")
    if not y or _read(ic, [(int(y[0]), int(y[1]))]) == 0:
        # only yield + stall 0 is illegal, so only that pair is repaired
        return ic, False
    return _write(ic, [(st0, stl)], 1), True


def _candidate_words(schema: dict, v: dict, a: "Assignment", cs, ladder, pins):
    """The seed ladder (seed_ics) as fully written candidate words, best first. `cs` are the
    carriers `a` was solved over and `pins` the variant's (variant_pins). The read-back keeps the
    pins too: `_quieted` and `_ctrl_repair` write after the solver and must not corrupt the opcode
    (unless the assignment already clobbers a pin)."""
    if a.clobbers:
        pins = ()
    writes = list(a.free) + list(a.picks)
    out, seen = [], set()
    for ic0, src in ladder:
        for tag, start in (("quiet", _quieted(ic0, v, cs or (), a.picks)),
                           ("plain", ic0)):
            ic = apply_writes(start, writes)
            fixed, repaired = _ctrl_repair(schema, ic, list(a.picks))
            # never trade the assignment for the repair
            if repaired and _readback_ok(fixed, list(a.picks), pins):
                ic = fixed
            else:
                repaired = False
            if ic in seen or not _readback_ok(ic, list(a.picks), pins):
                continue
            seen.add(ic)
            out.append((ic, f"{src}/{tag}" + ("+ctrl" if repaired else "")))
    return out


def _render_and_route(schema: dict, vk: str, v: dict, ic: int):
    import schema_decode as SD
    routed = SD.find_variant_keys(schema, [ic])[0]
    text = SD.decode_ics(v, [ic])[0].strip() if routed == vk else ""
    return routed, text


def synthesize(schema: dict, vk: str, mods, *, arch: str | None = None,
               oracle: bool = False, index: SupportIndex | None = None,
               deep: bool = True, clean_only: bool = False,
               seeds=(), plain_ok: bool = False) -> dict:
    """Build an encoding of `vk` that prints `mods`, and check it.

    `seeds` (caller-vouched words) go before the ladder. With `plain_ok` an
    empty `mods` asks for the bare head: carriers quieted, and a candidate that
    still prints a head modifier does not count. The word is routed by the
    router, rendered by the decoder and, with `oracle=True`, disassembled by
    nvdisasm."""
    toks = normalize(mods)
    plain = not toks and plain_ok
    bad = None if plain else check_tokens(toks)
    if bad:
        return {"ok": False, "error": bad}
    idx = index or support_index(schema)
    with _whole(idx):
        return _synthesized(schema, idx, vk, toks, plain, arch, oracle, deep, clean_only, seeds)


def _synthesized(schema: dict, idx: SupportIndex, vk: str, toks, plain: bool, arch, oracle: bool,
                 deep: bool, clean_only: bool, seeds) -> dict:
    """synthesize's answer for checked tokens. It holds the variant whole throughout, in its
    caller's turn (_whole)."""
    v = (schema.get("variants") or {}).get(vk)
    if not v:
        return {"ok": False, "error": f"unknown variant {vk!r}"}
    row = None
    if plain or _solved(idx, vk, toks, clean_only=clean_only)[0] is not None:
        # a variant that does not solve builds no ladder (its witness search asks the engine)
        ladder = seed_ics(schema, vk, v, deep=deep, extra=seeds, fixed=idx.fixed.get(vk))
        row, words = _solved(idx, vk, toks, clean_only=clean_only, plain=plain, schema=schema,
                             v=v, ladder=ladder)
    if row is None:
        return {"ok": True, "vk": vk, "mods": list(toks),
                "verdict": "unsupported", "clean_only": bool(clean_only),
                "reason": "no assignment of this variant's carriers prints "
                          "all requested tokens"
                          + (" without a reserved (???/INVALID) value"
                             if clean_only else "")}
    attempts: list[dict] = []
    best: dict | None = None      # first routed-but-not-oracle-clean fallback
    for ic, src in words:
        routed, text = _render_and_route(schema, vk, v, ic)
        if routed != vk:
            attempts.append({"seed": src, "why": "routes-elsewhere",
                             "routed_to": routed})
            continue
        got = modifier_tokens(text)
        missing = sorted(t for t in toks if t not in got)
        if missing:
            attempts.append({"seed": src, "why": "render misses tokens",
                             "missing": missing, "text": text})
            continue
        if plain and head_parts(text)[1:]:
            attempts.append({"seed": src, "why": "render prints modifiers",
                             "text": text})
            continue
        if clean_only:
            # an untouched group can keep a reserved raw from the seed
            # (`UTCBAR.???1.FLUSH`); under clean-only the render decides: next seed
            dirty = sorted(t for t in got if _PLACEHOLDER_TOKEN_RE.match(t))
            if dirty:
                attempts.append({"seed": src, "why": "renders a reserved token",
                                 "reserved": dirty, "text": text})
                continue
        res = {"ok": True, "vk": vk, "mods": list(toks), "verdict": "routed",
               "ic_hex": f"{ic:032x}", "text": text, "seed": src,
               "assignment": row, "attempts": attempts,
               "semantics_version": SEMANTICS_VERSION,
               "clean_only": bool(clean_only)}
        if oracle:
            res.update(oracle_check(ic, text, arch or schema.get("arch") or "",
                                    toks, plain=plain))
            # prefer an oracle-confirmed word; fall back to this row
            if res.get("combo") != "oracle-confirmed":
                if best is None:
                    best = res
                attempts.append({"seed": src, "why": f"oracle {res['oracle']}",
                                 "text": text})
                continue
        return res
    if best is not None:
        best["attempts"] = attempts
        return best
    # rank failures: missing a token is a different finding from never routing
    whys = {x.get("why") for x in attempts}
    verdict = ("render-misses-tokens" if "render misses tokens" in whys
               else "render-prints-modifiers" if "render prints modifiers" in whys
               else "routes-elsewhere" if "routes-elsewhere" in whys
               else "renders-reserved-only" if "renders a reserved token" in whys
               else "unencodable")
    return {"ok": True, "vk": vk, "mods": list(toks), "verdict": verdict,
            "assignment": row, "attempts": attempts,
            "semantics_version": SEMANTICS_VERSION,
            "clean_only": bool(clean_only)}


def nvdisasm_arch(arch: str) -> str:
    """`sm_103a` -> `SM103a`, the spelling nvdisasm's --binary wants."""
    a = (arch or "").strip().lower()
    if not a.startswith("sm_"):
        return arch
    body = a[3:]
    return "SM" + (body[:-1] + body[-1] if body[-1].isalpha() else body)


def head_parts(text: str) -> tuple[str, ...]:
    """`@P0 LDG.E.128.STRONG.SYS R0, [R0]` -> ('LDG','E','128','STRONG','SYS')."""
    toks = (text or "").strip().split()
    if not toks:
        return ()
    tok = toks[1] if toks[0].startswith("@") and len(toks) > 1 else toks[0]
    return tuple(p.upper() for p in tok.split(".") if p)


def oracle_check(ic: int, text: str, arch: str, mods=(), plain: bool = False) -> dict:
    """nvdisasm on the 16 bytes, with two separate verdicts: `oracle` compares
    the whole line (the defect signal: ok / mismatch / illegal), `combo` asks
    whether the requested modifiers print. A word can mismatch on an operand
    while its head agrees (`897.LDG_P_R_R` without the trailing `!PT`), and that
    is still proof the combination is real."""
    try:
        from rsi_core import nvdisasm as nvd
        gold = nvd.words([int(ic)], nvdisasm_arch(arch))[0]
    except Exception as exc:            # operational failure is NOT a verdict
        return {"oracle": "unavailable",
                "oracle_error": f"{type(exc).__name__}: {exc}"}
    if gold is None:
        return {"oracle": "illegal", "oracle_text": None,
                "combo": "oracle-illegal"}
    norm = lambda s: re.sub(r"\s+", " ", re.sub(r";\s*$", "", (s or "").strip()))
    same = norm(gold) == norm(text)
    got = modifier_tokens(gold)
    covers = all(t in got for t in mods)
    if plain:                           # the bare head: nvdisasm prints no modifier on it
        covers = not head_parts(gold)[1:]
    out = {"oracle": "ok" if same else "mismatch",
           "oracle_text": gold.strip(),
           "combo": ("oracle-confirmed" if covers else "oracle-refuted")
           if mods or plain else None}
    if not same:
        out["head_agrees"] = head_parts(gold) == head_parts(text)
    return out


# Candidate outcomes, best first: confirm picks one verdict per row after the
# whole ladder instead of taking the last rung's.
_VERDICT_RANK = {"routed": 0, "render-misses-tokens": 2,
                 "routes-elsewhere": 3, "unencodable": 4}


def _rank(row: dict) -> int:
    r = _VERDICT_RANK.get(row.get("verdict"), 5)
    if r == 0 and row.get("combo") in ("oracle-refuted", "oracle-illegal"):
        return 1        # routed, but the oracle disagrees: keep looking
    return r


def _remember(st: dict, row: dict) -> None:
    if "best" not in st or _rank(row) < _rank(st["best"]):
        st["best"] = row


def _hit_words(schema: dict, idx: SupportIndex, vk: str, toks, deep: bool):
    """A page hit's candidate words (_candidate_words), or None when it does not solve. The hit is
    solved again here, since query kept only its rows. The variant is read whole once, for the
    ladder and the words, in this request's turn when the index is native (_whole), and let go
    before the turn ends."""
    with _whole(idx):
        v = (schema.get("variants") or {}).get(vk)
        if v is None:
            return None
        ladder = seed_ics(schema, vk, v, deep=deep, fixed=idx.fixed.get(vk))
        words = _solved(idx, vk, toks, schema=schema, v=v, ladder=ladder)[1]
        del v
    return words


def _whole(idx: SupportIndex):
    """The turn in which a request holds a variant of `idx`'s schema whole: _WHOLE for a native
    index, and nothing for a plain one, whose schema keeps every variant anyway."""
    return _WHOLE if idx.native else contextlib.nullcontext()


def confirm(schema: dict, hits: list[dict], mods, *, arch: str | None = None,
            oracle: bool = False, deep: bool = True) -> list[dict]:
    """Upgrade schema-only hits in place (routed / routes-elsewhere / ...). The
    page walks the seed ladder in lockstep, one batched `find_variant_keys` per
    rung; a row is routes-elsewhere only after every seed was tried. A hit keeps
    only its candidate words while the ladder walks (_hit_words), and its variant
    is read again to render a word that routes."""
    import schema_decode as SD
    toks = normalize(mods)          # EXPLICIT: a caller that forgets the
    idx = support_index(schema)     # tokens must not get a silent "routed"
    variants = schema.get("variants") or {}
    pending: list[dict] = []
    every: list[dict] = []      # `pending` empties as the ladder walks, so the

    for h in hits:
        words = _hit_words(schema, idx, h["vk"], toks, deep)
        if words is None:
            continue
        pending.append({"h": h, "words": words, "i": 0})
        every.append(pending[-1])
        h["verdict"] = "unencodable"
    while pending:
        batch, nxt = [], []
        for st in pending:
            if st["i"] < len(st["words"]):
                st["ic"], st["src"] = st["words"][st["i"]]
                st["i"] += 1
                batch.append(st)
        if not batch:
            break
        routed = SD.find_variant_keys(schema, [st["ic"] for st in batch])
        landed_now = []
        for st, r in zip(batch, routed):
            h = st["h"]
            if r == h["vk"]:
                landed_now.append(st)
            else:
                _remember(st, {"ic_hex": f"{st['ic']:032x}", "seed": st["src"],
                               "verdict": "routes-elsewhere", "routed_to": r})
                if st["i"] < len(st["words"]):
                    nxt.append(st)
        # render this rung's winners first: a word that routes but misses a
        # token falls through to the next rung
        for st in landed_now:
            h, ic = st["h"], st["ic"]
            with _whole(idx):
                text = SD.decode_ics(variants[h["vk"]], [ic])[0].strip()
            missing = sorted(t for t in toks if t not in modifier_tokens(text))
            row = {"ic_hex": f"{ic:032x}", "seed": st["src"], "text": text,
                   "verdict": "routed" if not missing else "render-misses-tokens"}
            if missing:
                row["missing_tokens"] = missing
            if oracle:
                row.update(oracle_check(ic, text,
                                        arch or schema.get("arch") or "", toks))
            _remember(st, row)
            # keep walking while a better rung is possible (as `synthesize` does)
            if _rank(row) > 0 and st["i"] < len(st["words"]):
                nxt.append(st)
        pending = nxt
    # one verdict per row, after the whole ladder
    for st in every:
        best = st.get("best")
        if best:
            st["h"].pop("missing_tokens", None)
            st["h"].update(best)
    return hits


# ---- corpus evidence (head granularity) -----------------------------------------

_GRANULARITY = ("per-(vk, instruction head) from corpus_attest.head_combos — "
                "operand-modifier combinations are not jointly counted")


def attest_evidence(att: dict | None, vk: str, toks) -> dict:
    """Corpus rows whose head covers `toks`, from the attest artifact."""
    if not att:
        return {"available": False,
                "reason": "no corpus_attest.json for this arch"}
    hc = (att.get("head_combos") or {}).get(vk) or {}
    want = set(toks)
    matching = []
    for head, rows in hc.items():
        if want <= {p.upper() for p in str(head).split(".") if p}:
            matching.append({"head": head, "rows": int(rows)})
    matching.sort(key=lambda r: -r["rows"])
    total_rows = int(((att.get("variants") or {}).get(vk) or {}).get("rows") or 0)
    return {"available": True,
            "heads_matching": matching,
            "rows_matching": sum(r["rows"] for r in matching),
            "rows_variant": total_rows,
            "heads_total": len(hc),
            "granularity": _GRANULARITY}


def load_attest(repo: str, arch: str) -> dict | None:
    p = os.path.join(repo, "schemas", arch, "corpus_attest.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def corpus_scan(row_cache: str, toks, *, limit: int = 5,
                max_rows: int | None = None) -> dict:
    """Count corpus rows whose text carries every token in `toks`, read from the
    row cache the attest artifact was built from, on token boundaries."""
    import rowcache_io as RC
    want = set(normalize(toks))
    # Any-token prefilter, dot-prefixed (modifiers follow a dot) and
    # case-insensitive (`.reuse` is lowercase). Any, not all: the controls need
    # rows carrying only part of the combination.
    probe = [(b"." + t.encode(), b"." + t.lower().encode()) for t in want]
    n = 0
    rows = 0
    examples = []
    per_token = {t: 0 for t in want}
    minus_one = {t: 0 for t in want} if len(want) > 1 else {}
    t0 = time.time()
    for ic, raw in RC.iter_binary_rows(row_cache):   # (ic, sass BYTES | None)
        rows += 1
        if max_rows and rows > max_rows:
            rows -= 1               # the limit must bound the DENOMINATOR too
            break
        if not raw or not any(u in raw or l in raw for u, l in probe):
            continue
        got = modifier_tokens(raw.decode("utf-8", "replace"))
        for t in want:
            if t in got:
                per_token[t] += 1
            if minus_one and (want - {t}) <= got:
                minus_one[t] += 1
        if want <= got:
            n += 1
            if len(examples) < limit:
                examples.append({"ic_hex": f"{ic:032x}",
                                 "text": raw.decode("utf-8", "replace").strip()})
    return {"row_cache": row_cache, "rows_scanned": rows, "rows_matching": n,
            "examples": examples, "mods": sorted(want),
            "rows_per_token": per_token, "rows_minus_one_token": minus_one,
            "seconds": round(time.time() - t0, 1)}


# ---- "why zero": a zero names its cause -----------------------------------------

def _blocking_carriers(idx: SupportIndex, vks, toks) -> list[dict]:
    """Rows for the carriers of `vks` that name several of `toks` but print only some of them in
    one value, one row per physical field (explain_unsat)."""
    blocking: list[dict] = []
    seen: dict[tuple, dict] = {}
    for k in vks:
        for c in idx.carriers[k]:
            named = c.all_tokens & set(toks)
            if len(named) < 2:
                continue          # cannot be the reason two tokens conflict
            # only values naming a requested token are evidence
            told = c.naming(named)
            # one physical field however many roles spell it: dedupe on bits and names
            key = (c.bits, frozenset(named), told["sha"])
            prev = seen.get(key)
            if prev is not None:
                if c.label not in prev["also_labelled"]:
                    prev["also_labelled"].append(c.label)
                continue
            if told["best"] >= len(named):
                continue        # one value already names them all: not blocking
            row = {
                "label": c.label, "kind": c.kind, "where": c.where,
                "bits": [list(b) for b in c.bits],
                "example_vk": k,
                "names": sorted(named),
                "max_jointly_named": told["best"],
                "values_naming_them": told["first"],
                "values_naming_them_total": told["total"],
                "values_total": told["values_total"],
                "also_labelled": [],
            }
            seen[key] = row
            blocking.append(row)
    return blocking


def explain_unsat(schema: dict, mods, *, mnemonic: str | None = None,
                  vk: str | None = None,
                  index: SupportIndex | None = None) -> dict:
    """Why no variant can print this combination: tokens no carrier names, the
    largest supported sub-combinations, and carriers naming several requested
    tokens that print only one value at a time."""
    toks = normalize(mods)
    idx = index or support_index(schema)
    scope = (idx.candidates((), vk=vk) if vk else
             sorted(idx.by_base.get(mnemonic.strip().upper(), ())) if mnemonic
             else None)

    def supported(sub) -> int:
        n = 0
        for k in idx.candidates(sub, mnemonic=mnemonic, vk=vk):
            n += _solve(idx, k, sub)[0] is not None
        return n

    unknown = []
    per_token = {}
    for t in toks:
        n = supported((t,))
        per_token[t] = n
        if n == 0:
            unknown.append(t)
    largest = []
    if not unknown and len(toks) > 1:
        for drop in (1, 2):
            if drop >= len(toks):
                break
            for sub in itertools.combinations(toks, len(toks) - drop):
                n = supported(sub)
                if n:
                    largest.append({"mods": list(sub), "variants": n})
            if largest:
                largest.sort(key=lambda r: -r["variants"])
                largest = largest[:5]
                break
    vks = scope if scope is not None else list(idx.carriers)
    # a carrier naming two requested tokens needs a variant that prints both, so only those
    # variants' carriers are read (the same rows, without computing every variant's carriers)
    hits = collections.Counter(k for t in set(toks) for k in idx.by_token.get(t, ()))
    blocking = _blocking_carriers(idx, [k for k in vks if hits[k] >= 2], toks)
    blocking.sort(key=lambda r: (-len(r["names"]), r["values_total"],
                                 r["label"]))
    return {"mods": list(toks), "per_token_variants": per_token,
            "tokens_no_carrier_names": unknown,
            "largest_supported_subsets": largest,
            "blocking_carriers": blocking[:5],
            "blocking_carriers_total": len(blocking),
            "scope": {"vk": vk, "mnemonic": mnemonic,
                      "variants": len(vks)}}


# ---- the one-call entry point the API and the CLI share -------------------------

def search(schema: dict, mods, *, arch: str = "", repo: str | None = None,
           mnemonic: str | None = None, vk: str | None = None,
           limit: int = 50, offset: int = 0, confirm_page: bool = True,
           oracle: bool = False, attest: dict | None = None,
           deep: bool = True) -> dict:
    """Query + page + confirm + corpus evidence: the whole answer, one call."""
    idx = support_index(schema)
    mnemonic = (mnemonic or "").strip().upper() or None   # canonical echo
    res = query(schema, mods, mnemonic=mnemonic, vk=vk, index=idx)
    if not res.get("ok"):
        return res
    toks = tuple(res["mods"])
    hits = res["hits"]
    total = len(hits)
    page = hits[offset:offset + limit]
    if confirm_page and page:
        confirm(schema, page, toks, arch=arch, oracle=oracle, deep=deep)
    if attest is None and repo:
        attest = load_attest(repo, arch)
    for h in page:
        h["corpus"] = attest_evidence(attest, h["vk"], toks)
    counts = dict(res["counts"])
    counts["routed"] = sum(1 for h in page if h["verdict"] == "routed")
    counts["routes_elsewhere"] = sum(1 for h in page
                                     if h["verdict"] == "routes-elsewhere")
    counts["corpus_witnessed"] = sum(
        1 for h in page if (h.get("corpus") or {}).get("rows_matching"))
    counts["off_corpus"] = sum(
        1 for h in page if (h.get("corpus") or {}).get("available")
        and not (h.get("corpus") or {}).get("rows_matching"))
    if oracle:
        counts["oracle_confirmed"] = sum(1 for h in page
                                         if h.get("combo") == "oracle-confirmed")
        counts["oracle_text_exact"] = sum(1 for h in page
                                          if h.get("oracle") == "ok")
    out = {"ok": True, "arch": arch, "mods": list(toks),
           "scope": {"mnemonic": mnemonic, "vk": vk},
           "counts": counts, "variants": page, "total": total,
           "limit": limit, "offset": offset,
           "truncated": total > offset + len(page),
           "granularity_note": _GRANULARITY,
           "index": idx.stats(),
           "semantics_version": SEMANTICS_VERSION}
    if total == 0:
        out["unsatisfiable"] = explain_unsat(schema, toks, mnemonic=mnemonic,
                                             vk=vk, index=idx)
    return out


# ---- JS parity fixture ----------------------------------------------------------
# Queries the browser mirror must reproduce row for row, one per clause the two
# could drift on: flags leg, compound head, operand carrier, constant,
# conditional, token boundary, unsat explanation.
PARITY_QUERIES = [
    {"mods": "E,128,STRONG,SYS", "mnemonic": "LDG"},
    {"mods": "E,128,STRONG,SYS", "mnemonic": None},
    {"mods": "F64,S64,RZ", "mnemonic": "I2F"},
    {"mods": "BF16,F64,FTZ", "mnemonic": "F2F"},
    {"mods": "ADD,128,SYS", "mnemonic": "ATOMG"},
    {"mods": "LTC128B", "mnemonic": "LDG"},
    {"mods": "128", "mnemonic": "LDG"},
    {"mods": "X", "mnemonic": "LEA"},
    {"mods": "MOV,U32", "mnemonic": "IMAD"},
    {"mods": "H1", "mnemonic": "HADD2"},
    {"mods": "REUSE", "mnemonic": "FFMA"},          # the operand reuse_bit leg
    {"mods": "REUSE,RZ", "mnemonic": "FADD"},       # reuse + a rounding mode
    {"mods": "E,STRONG,SYS,PRIVATE", "mnemonic": None},
]


def write_parity_fixture(schema: dict, arch: str, out: str,
                         schema_path: str | None = None) -> str:
    """Record this engine's answers, with the schema's sha256, for the test that holds the
    browser's modifier search (viewer/app/modcombo.js) to them row for row. Regenerate
    (`tools/modcombo.py parity-fixture --arch <a> --out <path>`) when the semantics version
    or the schema changes; never hand-edit."""
    idx = support_index(schema)
    rows = []
    for q in PARITY_QUERIES:
        res = query(schema, q["mods"], mnemonic=q["mnemonic"], index=idx)
        rec = {"mods": q["mods"], "mnemonic": q["mnemonic"],
               "counts": res.get("counts"),
               "hits": [{"vk": h["vk"], "base": h["base"],
                         "assignment": h["assignment"]}
                        for h in res.get("hits", [])]}
        if not rec["hits"]:
            u = explain_unsat(schema, q["mods"], mnemonic=q["mnemonic"],
                              index=idx)
            rec["unsatisfiable"] = {
                "per_token_variants": u["per_token_variants"],
                "tokens_no_carrier_names": u["tokens_no_carrier_names"],
                "blocking_carriers": u["blocking_carriers"],
                "largest_supported_subsets": u["largest_supported_subsets"]}
        rows.append(rec)
    stats = idx.stats()
    stats.pop("build_seconds", None)   # a wall clock in a committed fixture is
    payload = {                        # churn, not evidence
        "_meta": {
            "producer": "tools/modcombo.py parity-fixture",
            "arch": arch,
            "semantics_version": SEMANTICS_VERSION,
            "schema_sha256": (rio.sha256_file(schema_path) if schema_path
                              else None),
            "index": stats,
            "note": "GENERATED — the Python engine's answers, replayed against "
                    "the browser mirror in viewer/app/modcombo.js",
        },
        "queries": rows,
    }
    with open(out, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
        f.write("\n")
    return (f"wrote {out}: {len(rows)} queries, "
            f"{sum(len(r['hits']) for r in rows)} rows")


# ---- CLI ------------------------------------------------------------------------

def _repo_default() -> str:
    return os.path.dirname(_HERE)


def cli_arch_refused(arch: str, *, as_json: bool) -> bool:
    """Explain a CUDA-only modifier request before looking for its absent schema."""
    from rsi_core import distribution

    why = distribution.advanced_refusal(arch)
    if not why:
        return False
    if as_json:
        print(json.dumps({"ok": False, "code": "cuda_only_arch", "error": why}))
    else:
        print(why, file=sys.stderr)
    return True


def _load_schema(repo: str, arch: str):
    import schema_decode as SD
    path = os.path.join(repo, "schemas", arch, "schema.json")
    if not os.path.exists(path):
        raise SystemExit(f"no schema for {arch}: {path}")
    schema = VS.open_schema(path)   # json.load(open(path)), as the store holds it
    SD.register_schema_path(schema, path)
    SD.load_modifier_order_from_schema(schema)
    return schema, path


def _print_hits(res: dict) -> None:
    c = res["counts"]
    print(f"{c['schema_supported']} of {c['scope_variants']} {res['arch']} "
          f"variants can emit {'.'.join(res['mods'])}"
          f"  (prefiltered {c['candidates_prefiltered']}; showing "
          f"{len(res['variants'])} from offset {res['offset']})")
    for h in res["variants"]:
        corpus = h.get("corpus") or {}
        rows = corpus.get("rows_matching")
        tag = (f"corpus {rows:,}" if rows else "OFF-CORPUS"
               if corpus.get("available") else "corpus?")
        extra = ""
        if h.get("combo"):
            extra = f"  [{h['combo']}"
            if h.get("oracle") != "ok":
                extra += (f"; text {h['oracle']}"
                          + (", head agrees" if h.get("head_agrees") else ""))
            extra += "]"
        if h.get("routed_to"):
            extra += f" -> {h['routed_to']}"
        print(f"  [{h['verdict']:>16}] [{tag:>12}] {h['vk']:<44} "
              f"{h.get('text','')}{extra}")
        for row in (h.get("assignment") or {}).get("rows", []):
            if row.get("supplies"):
                bits = ("@[" + ",".join(f"{s}:{l}" for s, l in row["bits"]) + "]"
                        if row["bits"] else "")
                print(f"        {row['label']}{bits} = {row['name']!r} "
                      f"-> {'.'.join(row['supplies'])}")
    if res.get("unsatisfiable"):
        u = res["unsatisfiable"]
        print("  ZERO IS EVIDENCE:")
        for t, n in u["per_token_variants"].items():
            print(f"    {t:<12} alone: {n} variants")
        for b in u["blocking_carriers"]:
            print(f"    blocking: {b['label']} {b['bits']} names "
                  f"{'+'.join(b['names'])} but prints at most "
                  f"{b['max_jointly_named']} of them at once "
                  f"(e.g. {b['example_vk']}; {b['values_total']} values)")
            print(f"      values naming them: "
                  f"{', '.join(b['values_naming_them'])}")
        for s in u["largest_supported_subsets"]:
            print(f"    supported subset: {'.'.join(s['mods'])} "
                  f"({s['variants']} variants)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("query", help="which variants can emit these modifiers")
    q.add_argument("--arch", default="sm_103a")
    q.add_argument("--repo", default=_repo_default())
    q.add_argument("--mods", required=True)
    q.add_argument("--mnemonic")
    q.add_argument("--vk")
    q.add_argument("--limit", type=int, default=50)
    q.add_argument("--offset", type=int, default=0)
    q.add_argument("--no-confirm", action="store_true",
                   help="schema support only: no encoding, no router")
    q.add_argument("--oracle", action="store_true",
                   help="also disassemble each confirmed word with nvdisasm")
    q.add_argument("--json", action="store_true")

    s = sub.add_parser("synth", help="synthesize + verify one example encoding")
    s.add_argument("--arch", default="sm_103a")
    s.add_argument("--repo", default=_repo_default())
    s.add_argument("--vk", required=True)
    s.add_argument("--mods", required=True)
    s.add_argument("--oracle", action="store_true")
    s.add_argument("--json", action="store_true")

    e = sub.add_parser("explain", help="why a combination is unsupported")
    e.add_argument("--arch", default="sm_103a")
    e.add_argument("--repo", default=_repo_default())
    e.add_argument("--mods", required=True)
    e.add_argument("--mnemonic")
    e.add_argument("--json", action="store_true")

    c = sub.add_parser("corpus-scan",
                       help="count real corpus rows carrying these modifiers")
    c.add_argument("--mods", required=True)
    c.add_argument("--row-cache", required=True)
    c.add_argument("--limit", type=int, default=5)
    c.add_argument("--json", action="store_true")

    ix = sub.add_parser("index", help="build the support index and report it")
    ix.add_argument("--arch", default="sm_103a")
    ix.add_argument("--repo", default=_repo_default())
    ix.add_argument("--json", action="store_true")

    pf = sub.add_parser("parity-fixture",
                        help="record this engine's answers for the browser mirror's test")
    pf.add_argument("--arch", default="sm_103a")
    pf.add_argument("--repo", default=_repo_default())
    pf.add_argument("--out", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "corpus-scan":
        res = corpus_scan(args.row_cache, args.mods, limit=args.limit)
        if args.json:
            print(json.dumps(res, indent=1))
        else:
            print(f"{res['rows_matching']:,} of {res['rows_scanned']:,} corpus "
                  f"rows carry {'.'.join(res['mods'])} "
                  f"({res['seconds']}s)")
            for x in res["examples"]:
                print(f"  {x['ic_hex']}  {x['text']}")
        return 0

    if cli_arch_refused(args.arch, as_json=getattr(args, "json", False)):
        return 2
    schema, schema_path = _load_schema(args.repo, args.arch)

    if args.cmd == "index":
        st = support_index(schema).stats()
        print(json.dumps(st, indent=1) if args.json else
              f"{args.arch}: {st['tokens']} tokens, "
              f"{st['token_variant_pairs']} (token,variant) pairs over "
              f"{st['variants']} variants in {st['build_seconds']}s")
        return 0

    if args.cmd == "parity-fixture":
        print(write_parity_fixture(schema, args.arch, args.out, schema_path))
        return 0

    if args.cmd == "explain":
        res = explain_unsat(schema, args.mods, mnemonic=args.mnemonic)
        print(json.dumps(res, indent=1) if args.json else
              json.dumps(res, indent=1))
        return 0

    if args.cmd == "synth":
        res = synthesize(schema, args.vk, args.mods, arch=args.arch,
                         oracle=args.oracle)
        if args.json:
            print(json.dumps(res, indent=1))
        else:
            print(f"{res.get('verdict')}: {res.get('ic_hex','-')}  "
                  f"{res.get('text','')}")
            if res.get("oracle"):
                print(f"  nvdisasm({args.arch}) = {res.get('oracle')}: "
                      f"{res.get('oracle_text')}")
            for a in res.get("attempts") or []:
                print(f"  seed {a['seed']}: {a['why']} "
                      f"{a.get('routed_to') or a.get('missing') or ''}")
        return 0 if res.get("verdict") in ("routed",) else 1

    res = search(schema, args.mods, arch=args.arch, repo=args.repo,
                 mnemonic=args.mnemonic, vk=args.vk, limit=args.limit,
                 offset=args.offset, confirm_page=not args.no_confirm,
                 oracle=args.oracle)
    if args.json:
        print(json.dumps(res, indent=1))
        return 0 if res.get("ok") else 1
    if not res.get("ok"):
        print(f"REFUSED: {res.get('error')}", file=sys.stderr)
        return 1
    _print_hits(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
