"""Free-form SASS text -> 128-bit instruction word, as a thin client over the
resident Rust assembler (`regen-rs/target/fast/sass serve`), one server per
schema path shared by every SassAssembler in the process.

    asm = load("schema.json")                         # or SassAssembler(path)
    r = asm.assemble(text, control=None, reuse=None)  # ic, vk, builder_vk, sass
    asm.route(ic)                                     # -> vk | None
    AssembleError (.reasons)                          # raised on failure

Fail-closed: it never returns bytes whose canonical decode differs from the
request, and every refusal subclasses AssembleError.

Oracle verification. The acceptance gate checks bytes against the schema's own
decode, so a schema that is wrong about a field still passes (0.3-2.4% of legal
texts on sm_100a..120a). So by default every word is also read back through
nvdisasm (rsi_core.nvdisasm.words), whose text must equal the request, else
OracleMismatchError; oracle_verify=False (per call or per instance) or
SASS_ASSEMBLE_ORACLE_VERIFY=0 turns it off. Branch targets are masked: they
depend on an address the probe does not have. A word nvdisasm has read before is
a store hit (free); new words cost one nvdisasm run per call (0.2-0.3 s cold,
~15 ms through the fork server; 2,200 new words in one batch +0.7 s), so batch
with assemble_batch, never one assemble() per row of a kernel.

Coverage escalation. `schemas/<arch>/coverage_absent.json` lists windows whose
value never varies in the corpus; writing another value there escalates the row
to oracle verification, failing closed without nvdisasm. A missing or sha-stale
sidecar escalates every row. SASS_ASSEMBLE_ORACLE_VERIFY=0 is the only opt-out.

Control-word vocabulary. nvdisasm also validates the control word per opcode
(LDCU refuses a read barrier on Blackwell, a store refuses a write barrier).
`control_vocab/<arch>.json` holds per-variant accepted-value
masks; a table that does not bind the loaded schema is dark, and then only the
neutral barrier/wait defaults are vouched. An unvouched value escalates the row,
or refuses with ControlWordUnvouchedError when verification is off. A word
nvdisasm refuses only for a control field raises ControlWordRefusedError.

`control`: stall / yield / wr_barrier / rd_barrier / wait_mask (default stall=1,
barriers off). Values that cannot be encoded as asked raise ControlWordError,
never wrap; yield=1 with stall=0 or stall>=12 is illegal on every arch. `reuse`:
None takes the text's `.reuse` hints, an int forces bits 122-125.

A schema dict instead of a path is spilled to a private temp file, so later
mutations are invisible. With a schema path, `reserved_overrides.json` beside it
is applied at construction (`reserved_overrides=None` loads the bytes as-is).

Silicon legality. An encoding `schemas/<arch>/silicon_legality.json` records as
sm-illegal or oracle-rejected raises SmIllegalError (inside the result list in
assemble_batch); opt out with allow_illegal=True or SASS_ASSEMBLE_ALLOW_ILLEGAL=1,
or legality=None. The check is text-keyed: a clean assemble only means "not
known-bad by text" (sass_legality.KNOWN_GAPS).
"""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import threading

_TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_TOOLS)
for _p in (_TOOLS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import schema_decode as SD  # noqa: E402  (parse_float + load_modifier_order)
from rsi_core import ctrl as _rctrl, forksafe, identity as _identity, sched_presets, toolkit  # noqa: E402
from rsi_core import distribution
from rsi_core.arches import canonical_arch, sm_token  # noqa: E402

import sass_client as _SC  # noqa: E402
from sass_client import (  # noqa: E402,F401
    BUILD_HINT as _BUILD_HINT,
    drop_server,
    _statkey,
    request as _request,
    request_batch as _request_batch,
    assembly_batch as _assembly_batch,
)
# The split modules' names stay importable from here: callers across the repo
# (analysis/, kernelbox, the gates and tests) import them as sass_assemble.<name>.
from sass_assemble_errors import (  # noqa: E402,F401
    AssembleError, AugmentCacheError, ControlWordError, ControlWordRefusedError,
    ControlWordUnvouchedError, ElidedOperandError, ElidedSourceError,
    LegalityIdentityError, LegalityUnavailableError, OracleMismatchError,
    OracleUnavailableError, ReservedFieldError, SchemaChangedError, SmIllegalError)
from sass_assemble_advice import (  # noqa: E402,F401
    _ZERO_CANDIDATES, _f2fp_error_note, _f2fp_layers_module, _f2fp_warn, _illegal_msg,
    _legality_warn, _legality_warned, _no_writer_note, _operand_rules, _refuse_policy,
    _unknown_mnemonic_note, _ur_silicon, _ur_warn, _warn_legality_unavailable)
from sass_assemble_text import (  # noqa: E402,F401
    _RW_CLASSIFY, _branch_target_offset, elided_source_refusal, _elision_binds_written,
    _elision_judgement, guard_predicate, _imm_raw, _imm_raw_candidates,
    modifier_order_matches, null_slot_role, _strip_line, _wins, _wlen,
    _wread, _wwrite, mask_pcrel_target, strip_null_terms, strip_trailing_default_pred)
from sass_assemble_reserved import (  # noqa: E402,F401
    _AUGMENT_TOUCH_EVERY_S, _OVERRIDES_BASENAME, RESERVED_FIELDS,
    _augmented_schema_path, _cache_dir_of, _is_missing_augmented, _open_entry,
    reserved_field_error, _touch_cache_entry)
from sass_assemble_augment import apply_reserved_overrides, apply_schema_fills  # noqa: E402,F401
from sass_assemble_sched import (  # noqa: E402,F401
    _SCHED_MODES, _SCHED_PRESETS, _SCHED_WORDS, _parse_sched_spec, _sched_arch, check_sched_invariants,
    predict_schedule, print_schedule, scheduled_texts)

MASK128 = (1 << 128) - 1


def __getattr__(name):
    # SASS_BIN is the engine the client runs now (rsi_core.paths.sass_bin, read at each use), not
    # a path frozen at import. The viewer's evidence and the frozen factory still read it here.
    if name == "SASS_BIN":
        return _SC.SASS_BIN
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

@functools.cache
def _warn_dict_spill():
    """Once per process."""
    print("sass_assemble: SassAssembler(dict) spills the schema to a temp file for the resident Rust server; "
          "pass a path when you have one", file=sys.stderr)

ORACLE_VERIFY_ENV = "SASS_ASSEMBLE_ORACLE_VERIFY"
ORACLE_ARCH_ENV = "SASS_ASSEMBLE_ORACLE_ARCH"
#: no longer read (verify asks rsi_core.nvdisasm, one store); the frozen factory still sets it
ORACLE_CACHE_ENV = "SASS_ASSEMBLE_ORACLE_CACHE"
#: the CUDA release whose nvdisasm is the oracle of record
ORACLE_CUDA_RELEASE = toolkit.ORACLE_RELEASE
ORACLE_ESCAPE_HINT = (
    f"Last resort, for BATCH/no-nvdisasm contexts ONLY: {ORACLE_VERIFY_ENV}=0 assembles WITHOUT oracle "
    f"verification. The bytes are then only schema-verified — the state that has produced legal-but-WRONG "
    f"emissions confirmed on silicon (launch cleanly, silently clobber predicate registers). The remedy for "
    f"an interactive user is restoring the oracle, never this flag.")

_TRUEISH = ("1", "true", "yes", "on")
_FALSEISH = ("0", "false", "no", "off")
_ARCH_DIR_RE = re.compile(r"^sm_\d+[a-z]*$")

_COVERAGE_BASENAME = "coverage_absent.json"
_coverage_warned = set()      # schema dirs already warned about a dark gate


def env_oracle_verify(default=None):
    """Tri-state read of SASS_ASSEMBLE_ORACLE_VERIFY: True / False / `default`
    when unset or empty."""
    raw = os.environ.get(ORACLE_VERIFY_ENV) or ""
    val = raw.strip().lower()
    if not val:
        return default
    if val not in _TRUEISH + _FALSEISH:
        raise ValueError(f"{ORACLE_VERIFY_ENV}={raw!r}: expected one of {_TRUEISH + _FALSEISH}")
    return val in _TRUEISH


_deferred = threading.local()
# the judgements open on this thread, each the reply mark it opened at (`_bound_to_engine`)
_judging = threading.local()
# a moved schema stat is hashed under it once for a burst, and a schema's parse is held together
# with the stat key and sha256 it was read at (`_settle`, `schema`); free in a forked child
_SETTLE_LOCK = forksafe.fresh(threading.Lock())


def _open_judgement():
    marks = getattr(_judging, "marks", None)
    if marks is None:
        marks = _judging.marks = []
    marks.append(_SC.answered_mark())


def _close_judgement():
    _judging.marks.pop()
    if not _judging.marks:
        _SC.forget_answered()


def _judgement_mark():
    """The reply mark of the innermost open judgement, else 0 (every reply this thread holds)."""
    marks = getattr(_judging, "marks", None)
    return marks[-1] if marks else 0


def _one_judgement(fn):
    """`fn` judges the replies its own requests got: a nested judgement leaves the outer's alone."""
    @functools.wraps(fn)
    def judged(*args, **kwargs):
        _open_judgement()
        try:
            return fn(*args, **kwargs)
        finally:
            _close_judgement()
    return judged


def nvdisasm_version_note(ident) -> "str | None":
    """One line when the nvdisasm `ident` (rsi_core.nvdisasm.Identity) names is not CUDA
    ORACLE_CUDA_RELEASE's, else None."""
    m = re.search(r"release\s*(\d+\.\d+)", ident.banner or "")
    if m and m.group(1) == ORACLE_CUDA_RELEASE:
        return None
    got = (f"is CUDA {m.group(1)}, not {ORACLE_CUDA_RELEASE}" if m else
           "did not report a CUDA release (`--version`)")
    from rsi_core.nvdisasm import FIX
    return (f"nvdisasm at {ident.path} {got}: the oracle of record is CUDA {ORACLE_CUDA_RELEASE}'s, "
            f"so this verdict may be the toolkit's, not the schema's. Fix: {FIX}, then retry.")


class deferred_oracle_verify:
    """Batch every oracle check made inside the block into one nvdisasm probe at exit.

        with sass_assemble.deferred_oracle_verify():
            words = [asm.assemble(t, control=c)["ic"] for t, c in rows]

    The block is the fail-closed unit: end it before the words are used, never
    yield/await out of it, and never swallow an exception from its exit. Blocks
    nest; an exception in flight drops the pending rows. Thread-local."""

    def __enter__(self):
        stack = getattr(_deferred, "stack", None)
        if stack is None:
            stack = _deferred.stack = []
        stack.append([])
        _open_judgement()               # the block is one unit of judgement (`_bound_to_engine`)
        return self

    @staticmethod
    def active():
        """True while a deferred block is open on this thread; an enclosing
        block verifies nested rows in one probe."""
        return bool(getattr(_deferred, "stack", None))

    def __exit__(self, exc_type, _exc, _tb):
        try:
            return self._judge(exc_type)
        finally:
            _close_judgement()

    @staticmethod
    def _judge(exc_type):
        rows = _deferred.stack.pop()
        if exc_type is not None or not rows:
            return False
        by_asm = {}
        for asm, text, result in rows:
            by_asm.setdefault(id(asm), (asm, []))[1].append((text, result))
        for asm, items in by_asm.values():
            bad = asm._oracle_check([(i, t, r) for i, (t, r) in enumerate(items)])
            # Order-mismatch rows refuse here too: nvdisasm confirmed the
            # emitted bytes read back as another instruction.
            if bad:
                raise bad[min(bad)]
            # The readback cannot see hidden reserved spans.
            errs = asm._elision_errors([(i, t, r, True) for i, (t, r) in enumerate(items)])
            if errs:
                raise errs[min(errs)]
        return False


def _defer_row(asm, text, result):
    """Queue a word (a copy of its result) for the innermost deferred block;
    True when one is open."""
    stack = getattr(_deferred, "stack", None)
    if not stack:
        return False
    stack[-1].append((asm, text, dict(result)))
    return True


def oracle_arch_token(arch):
    """schema/lineinfo arch spelling -> the oracle's ('sm_103a' -> 'SM103a'); a
    string that names no arch passes as it is."""
    return sm_token(arch) if canonical_arch(arch) else str(arch).strip()


def schema_dir_arch(arch):
    """Inverse of oracle_arch_token ('SM100a' -> 'sm_100a'); "" when not an arch."""
    return canonical_arch(arch) or ""


def _key_arch(schema):
    """A schema's "arch" key in tree spelling, "" when it has none."""
    return schema_dir_arch(schema.get("arch")) if isinstance(schema, dict) else ""


# The newest schema parses of this process, shared by every assembler that reads the same bytes:
# {path: (stat signature, stat key, sha256 of the bytes parsed, parse)}, least recently used first.
# A path whose full stat signature (device, inode, size and both timestamps) is unchanged since its
# bytes were read is served without a read, an aug_* entry too, though `_statkey` leaves its
# timestamps out so that the cache GC's touch does not respawn its server; after a touch the memo
# reads and hashes the entry once and finds its parse by the hash. Any other path is read once, and
# those very bytes are hashed and parsed (or matched by their hash to a kept parse), so a parse is
# never filed under bytes it was not made from. Only a write through a writable mmap keeps both
# timestamps, and no writer of a schema or an augmented entry maps one: every writer of the shipped
# schema and of the augment cache writes a new file and renames it into place, and the gate tools
# that rewrite their own scratch copies in place do so with write(2), which moves ctime, so the full
# signature catches them.
# Each parse is read-only (_frozen_object), so no caller can change what another one reads.
# Every Session builds its own assembler, so a lane worker forked from the warm parent parsed the
# 22.8 MB augmented sm_120a schema again though its parent held the same parse; on a scratch serve
# (n=12 a side) keeping it took a fresh worker's first inline SASS patch
# from 2,631 to 2,239 ms and its private memory from 213 to 121 MiB. A serve's worker reads two
# files per arch (the schema and its augmented copy), so _PARSED_MAX keeps two arches; a tool that
# builds an assembler per temporary schema (reserved_value_transplant's gate) keeps at most that
# many parses beyond those its live assemblers hold. An entry whose path no longer names the file
# it read goes at the next store.
_PARSED: "collections.OrderedDict[str, tuple]" = collections.OrderedDict()
_PARSED_MAX = 4
_PARSED_LOCK = forksafe.fresh(threading.Lock())


def _parsed_get(path, sig):
    """(stat key, sha256 of the bytes, parse) of ``path`` when its file still has the stat signature it
    had when read, else None."""
    with _PARSED_LOCK:
        hit = _PARSED.get(path)
        if hit is None or hit[0] != sig:
            return None
        _PARSED.move_to_end(path)
        return hit[1], hit[2], hit[3]


def _parsed_by_sha(sha):
    """A kept parse of bytes with the sha256 ``sha`` (another path, or an older version of one), or None."""
    with _PARSED_LOCK:
        return next((entry[3] for entry in _PARSED.values() if entry[2] == sha), None)


def _parsed_put(path, sig, statkey, sha, schema):
    """Keep ``schema`` as the parse of ``path``: the oldest entries past _PARSED_MAX go, and so does
    any entry whose path is gone or names another file. Only deletions come before the one insert,
    so a fork in the middle leaves a child at most _PARSED_MAX entries."""
    with _PARSED_LOCK:
        _PARSED.pop(path, None)
        for other, entry in list(_PARSED.items()):
            now = _identity.file_sig(other)
            if now is None or now[:2] != entry[0][:2]:
                del _PARSED[other]
        while len(_PARSED) >= _PARSED_MAX:
            _PARSED.popitem(last=False)
        _PARSED[path] = (sig, statkey, sha, schema)


def _read_only(self, *args, **kwargs):
    raise TypeError("a schema an assembler parsed is shared by every assembler of the same bytes, so it "
                    "is read-only; change a copy (copy.deepcopy gives plain dicts and lists)")


class _FrozenDict(dict):
    """A dict of a schema parse: reads as a dict, refuses writes, and copies, pickles and
    deep-copies as a plain dict."""
    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _read_only

    def __reduce_ex__(self, protocol):
        return dict, (dict(self),)


class _FrozenList(list):
    """A list of a schema parse, read-only as _FrozenDict is."""
    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _read_only
    append = extend = insert = pop = remove = clear = sort = reverse = _read_only

    def __reduce_ex__(self, protocol):
        return list, (list(self),)


def _frozen_list(items):
    if list in map(type, items):          # only a list that holds lists needs a pass of its own
        items = [_frozen_list(x) if type(x) is list else x for x in items]
    return _FrozenList(items)


def _frozen_object(obj):
    """json's object_hook for a schema parse, so that each object and list comes out read-only. In
    a benchmark (best of 8 interleaved runs) it added 40 to 80 ms to a cold parse of the
    21 MB sm_120a schema or its 36.9 MB augmented copy, and nothing to a hit, a read or memory."""
    if list in map(type, obj.values()):
        for key, value in obj.items():
            if type(value) is list:
                obj[key] = _frozen_list(value)
    return _FrozenDict(obj)


def _digest_at(path, key):
    """sha256 of the bytes the file at `path` holds at stat key `key` (`_statkey`), or None (it
    moved, is no regular file, or cannot be read). The bytes are read through one descriptor whose
    own stat names that key and does not move during the read, timestamps included even where the
    key leaves them out: a directory swapped on the way cannot lend another file's bytes, and a
    rewrite during the read is seen. The open never blocks (`_open_entry`), so a FIFO put at the
    path cannot hang the settle lock."""
    try:
        with _open_entry(path) as f:
            before = os.fstat(f.fileno())
            if _SC._statkey_of(path, before) != key:
                return None
            data = f.read()
            after = os.fstat(f.fileno())
    except OSError:
        return None
    whole = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)  # noqa: E731
    return hashlib.sha256(data).hexdigest() if whole(before) == whole(after) else None


def _statkey_or_none(path):
    """`_statkey(path)`, or None when the file cannot be stat'ed. It reads this
    module's `_statkey`, as `_load_schema` and `_bind_dict` do, so every stat of
    the schema identity goes through one binding (sass_assemble_reserved keeps
    its own for the cache)."""
    try:
        return _statkey(path)
    except OSError:
        return None


# Cap on the oracle-refusal candidate retry walk; each round is one nvdisasm
# probe. A server reply without `cand` stops the walk.
_ORACLE_RETRY_CAP = 12


class _Arbitration:
    """One row's candidate retry after nvdisasm refuses its bytes: the candidates
    excluded so far, and the refusal to raise when they run out. The first hard
    refusal (the preferred encoding's diagnosis) wins over a soft reorder, which is
    kept only in case no candidate reads back exactly."""
    __slots__ = ("exclude", "first_err", "soft_err")

    def __init__(self):
        self.exclude = []
        self.first_err = None
        self.soft_err = None

    def note(self, err) -> None:
        if getattr(err, "soft_reorder", False):
            if self.soft_err is None:
                self.soft_err = err
        elif self.first_err is None:
            self.first_err = err

    def retry_with(self, cand, round_) -> bool:
        """Exclude `cand` and retry, unless the rounds or the candidates are spent."""
        if round_ >= _ORACLE_RETRY_CAP or not cand or cand in self.exclude:
            return False
        self.exclude.append(cand)
        return True

    def final_error(self):
        """The refusal once candidates are spent, or None when nothing was refused."""
        return self.first_err if self.first_err is not None else self.soft_err


def _candidate(reply):
    """The candidate a successful native reply built through, else None."""
    return (reply.get("cand") or reply.get("builder_vk")) if reply and reply.get("ok") else None


# (name, shift, width, default), bits 105-121
_CONTROL_FIELDS = tuple((name, *_rctrl.CTRL_FIELDS[field], default)
                        for name, field, default in (("stall", "stall", 1), ("yield", "yield", 0),
                                                     ("wr_barrier", "wbar", 7),
                                                     ("rd_barrier", "rbar", 7),
                                                     ("wait_mask", "wait", 0)))

# name -> (shift, width, default), plus the reuse nibble (122-125). Tables key
# reuse by bit 109 (`reuse@y0` / `reuse@y1`).
_VOCAB_FORMAT = "control-vocab@2"
_VOCAB_LAYOUT = {name: (shift, width, dflt) for name, shift, width, dflt in _CONTROL_FIELDS}
_VOCAB_LAYOUT["reuse"] = (122, 4, 0)
_VOCAB_ORDER = tuple(_VOCAB_LAYOUT)
# a table's `fields` as they must read
_VOCAB_TABLE_FIELDS = {k: list(v) for k, v in _VOCAB_LAYOUT.items() if k != "reuse"}
_VOCAB_TABLE_FIELDS["reuse@y0"] = _VOCAB_TABLE_FIELDS["reuse@y1"] = list(_VOCAB_LAYOUT["reuse"])
_VOCAB_KEYS = frozenset(_VOCAB_TABLE_FIELDS)
# with no mask for them, only the neutral default (no barrier, no wait) is vouched
_SCOREBOARD_FIELDS = ("wr_barrier", "rd_barrier", "wait_mask")
# one opcode-independent rule (validate_control) governs these; a table judges
# them only where its mask restricts them
_GLOBAL_RULE_FIELDS = ("stall", "yield")
_VOCAB_BASENAME = "control_vocab.json"        # beside a schema that ships its own
_VOCAB_DIR = os.path.normpath(os.path.join(_TOOLS, "..", "control_vocab"))  # <arch>.json
_vocab_warned = set()                         # schema dirs already warned about
_UNVOUCHED_WHY = {
    "refused": "nvdisasm refused it on every body of this variant the census probed",
    "unprobed": "the census did not probe this field for this variant",
    "unwitnessed": "the census reached no word of this variant",
    "base-refused": "no word of this variant decoded with the census's neutral control word",
    "dark": "no control-word vocabulary binds this schema",
}


def control_values(ic):
    """{field: raw value} of a word's control half (bits 105-125)."""
    return {name: (ic >> s) & ((1 << w) - 1) for name, (s, w, _d) in _VOCAB_LAYOUT.items()}


def _put_fields(ic, values, keep=0):
    """`ic` with each control field in `values` ({field: raw value}) set, except `keep` bits."""
    for name, value in values.items():
        s, w, _d = _VOCAB_LAYOUT[name]
        m = (((1 << w) - 1) << s) & ~keep
        ic = (ic & ~m) | ((value << s) & m)
    return ic


def _reset_fields(ic, names, keep=0):
    """`ic` with each named control field at its default, except `keep` bits."""
    return _put_fields(ic, {name: _VOCAB_LAYOUT[name][2] for name in names}, keep)


# The reason the native assembler gives when the schema's `control_legality`
# table vetoes the word a candidate built (its route gate sees no variant).
_ROUTER_VETO = "router returned unknown variant None"


def _ctrl_identity_bits(variant):
    """The variant's own opcode bits inside the control half (105-127): they
    select the instruction (some sm_75-sm_89 variants), so no control value
    may change them."""
    m = 0
    for key in ("opcode", "opcode_parts"):
        parts = variant.get(key) if isinstance(variant, dict) else None
        for part in parts if isinstance(parts, list) else [parts] if isinstance(parts, dict) else []:
            start, length = int(part.get("start") or 0), int(part.get("len") or 0)
            m |= ((1 << length) - 1) << start
    return m & (((1 << 23) - 1) << 105)        # bits 105-127


def _vocab_problem(doc, want_sha, schema_variants):
    """Why a parsed table cannot vouch for the loaded schema, or None.

    It must bind these schema bytes, use this layout, hold masks only for its
    probed fields, and account for exactly the schema's variants; otherwise a
    variant or field it does not mention would read as vouched."""
    if not isinstance(doc, dict):
        return "not a JSON object"
    if doc.get("format") != _VOCAB_FORMAT:
        return f"format {doc.get('format')!r}, want {_VOCAB_FORMAT!r}"
    meta = doc.get("_meta") if isinstance(doc.get("_meta"), dict) else {}
    got = meta.get("schema_sha256")
    if want_sha is None or got != want_sha:
        return f"schema_sha256 {str(got)[:12]} is not the loaded schema's {str(want_sha)[:12]}"
    fields = doc.get("fields")
    if not isinstance(fields, dict) or {k: list(v) for k, v in fields.items()} != _VOCAB_TABLE_FIELDS:
        return "its control-field layout is not this assembler's"
    probed = meta.get("probed_fields")
    if not isinstance(probed, list) or not set(probed) <= _VOCAB_KEYS:
        return f"_meta.probed_fields {probed!r} does not name control fields"
    witnessed, unwitnessed, refused = (doc.get("variants"), doc.get("unwitnessed"),
                                       doc.get("base_refused"))
    if not (isinstance(witnessed, dict) and isinstance(unwitnessed, list)
            and isinstance(refused, list)):
        return "variants / unwitnessed / base_refused missing"
    listed = list(witnessed) + list(unwitnessed) + list(refused)
    if not all(isinstance(vk, str) for vk in listed):
        return "a variant key is not a string"
    if len(listed) != len(set(listed)):
        return "a variant is listed twice"
    if schema_variants is None or set(listed) != schema_variants:
        missing = sorted(set(schema_variants or ()) - set(listed))
        extra = sorted(set(listed) - set(schema_variants or ()))
        return (f"its variants do not account for the loaded schema's ({len(missing)} missing {missing[:3]}, "
                f"{len(extra)} unknown {extra[:3]})")
    for vk, entry in witnessed.items():
        if not isinstance(entry, dict):
            return f"{vk}: entry is not an object"
        for key, mask in entry.items():
            if key == "bodies":
                continue
            if key not in probed:
                return f"{vk}: {key} is not among _meta.probed_fields"
            span = 1 << (1 << _VOCAB_TABLE_FIELDS[key][1])
            try:
                value = int(mask, 16)
            except (TypeError, ValueError):
                return f"{vk}: {key} mask {mask!r} is not hex"
            if not 0 < value < span:
                return f"{vk}: {key} mask {mask} is out of range"
    return None


def _first_binding(cands, problem, warned, warning):
    """(path, doc) of the first candidate that parses as JSON and that
    `problem(doc)` passes (returns None); a doc not shaped as the check reads is
    malformed, never a crash. When none passes: (None, why each failed), and
    `warning(why)` goes to stderr once per schema directory (`warned`)."""
    tried = []
    for path in cands:
        try:
            with open(path) as fh:
                doc = json.load(fh)
        except (OSError, ValueError) as e:
            tried.append(f"{path}: {e}")
            continue
        try:
            why = problem(doc)
        except (TypeError, ValueError, AttributeError, KeyError) as e:
            why = f"malformed ({type(e).__name__}: {e})"
        if why:
            tried.append(f"{path}: {why}")
            continue
        return path, doc
    why = "; ".join(tried)
    if os.path.dirname(cands[0]) not in warned:
        warned.add(os.path.dirname(cands[0]))
        print(warning(why), file=sys.stderr)
    return None, why


def _sha_problem(doc, want):
    """Why a sidecar does not bind the loaded schema bytes (`want`), or None."""
    got = (doc.get("_meta") or {}).get("schema_sha256")
    if want is None or got != want:
        return f"schema_sha256 {str(got)[:12]} is not the loaded schema's {str(want)[:12]}"
    return None


def _fmt_field(name, value):
    return f"{name}={value:#04x}" if name == "wait_mask" else \
        f"{name}={value:#06b}" if name == "reuse" else f"{name}={value}"


def _control_fields(control) -> dict:
    """{field: value} of a control dict, a missing or None field at its default;
    ControlWordError for a value that is not an int, does not fit its field, or
    makes no control word (yield=1 with stall 0 or 12-15)."""
    vals = {}
    for name, _shift, width, dflt in _CONTROL_FIELDS:
        v = control.get(name)
        v = dflt if v is None else v
        if isinstance(v, bool) or not isinstance(v, int):
            raise ControlWordError(
                f"control field {name!r} = {v!r} is not an int; refusing to silently substitute the default",
                [f"control field {name!r} = {v!r} is not an int"])
        # never masked: a truncated stall of 16 would encode as 0, a valid-looking word that means less
        if not 0 <= v <= (1 << width) - 1:
            raise ControlWordError(
                f"control field {name!r} = {v!r} does not fit its {width}-bit field (0..{(1 << width) - 1}); "
                f"refusing to silently truncate it into a different, valid-looking encoding",
                [f"control field {name!r} = {v!r} out of range"])
        vals[name] = v
    stall = vals["stall"]
    if vals["yield"] == 1 and (stall == 0 or stall >= 12):
        why = (f"control word (yield=1, stall={stall}) is not an encodable control word: nvdisasm rejects "
               f"yield=1 with stall=0 or stall>=12 on every arch; use stall 1..11 with yield=1, or yield=0")
        raise ControlWordError(why, [why])
    return vals


def validate_control(control):
    """Return the control dict unchanged, or raise ControlWordError. The Rust
    assembler checks too; checking here names the control, not the text."""
    if control is None:
        return None
    if not isinstance(control, dict):
        raise ControlWordError(
            f"control must be a dict of {{stall, yield, wr_barrier, "
            f"rd_barrier, wait_mask}}, got {type(control).__name__}")
    known = {n for n, _s, _w, _d in _CONTROL_FIELDS}
    for k in control:
        if k not in known:
            raise ControlWordError(
                f"unknown control field {k!r}; the fields are {', '.join(sorted(known))}",
                [f"unknown control field {k!r}"])
    _control_fields(control)
    return control


class SassAssembler:
    def __init__(self, schema, build_router=True, reserved_overrides="auto",
                 set_modifier_order=True, legality="auto", strict_legality=None,
                 allow_illegal=None, oracle_verify=True, arch=None):
        # `build_router` is kept for API compatibility: the server always routes.
        self._owns_tmp = False
        # Counts rebuilds of self._path: a changed value after a failed request
        # means another thread already recovered, so retry on its path.
        self._augment_lock = threading.Lock()
        self._augment_gen = 0
        self._augment_touched = 0.0
        self._augment_src = None          # sources of an augmented self._path
        self._augment_idents = None       # their identities when it was built
        self._augment_shas = None         # and their bytes' sha256, which a moved stat is checked against
        self._absent_sidecar = None       # the "auto" sidecar path that was missing at bind
        # `legality`: "auto" (beside the original schema path), a path, or None;
        # loaded lazily on first use.
        self._legality_opt = legality
        self._legality_src = None
        self._refuse = _refuse_policy(allow_illegal, strict_legality)
        self._oracle_verify = bool(oracle_verify)
        self._arch_override = arch
        self._arch_token = None
        # the reserved-field guard covers every instance but the raw-schema sidecar producers
        self._guard_reserved = reserved_overrides is not None
        # `_schema_arch` state: the declared "arch" key ("" = read, absent), the
        # `schemas/<arch>/` directory, and the identity of the file it was read from
        self._schema_arch_key = None
        self._schema_arch_pin = None
        self._schema_arch_cache = None
        self._schema_ident = None
        self._schema_sha = None             # sha256 of the bytes `_schema` was parsed from
        self._schema = None                 # parsed lazily (see `schema`)
        self.schema_changed = False
        self._legality_identity_error = None
        self._identity_bits_cache: dict = {}
        # the sidecars, loaded and revalidated by stat identity on use
        self._coverage_cache = self._coverage_ident = None
        self._coverage_dark = False
        self._coverage_unwitnessed = frozenset()
        self._coverage_enums: dict = {}
        self._vocab_cache = self._vocab_dark = None
        if distribution.CUDA_ONLY_SMS:
            folder = (os.path.basename(os.path.dirname(os.fspath(schema)))
                      if isinstance(schema, (str, os.PathLike)) else None)
            if why := distribution.advanced_refusal(arch, folder):
                raise ValueError(why)
        if isinstance(schema, (str, os.PathLike)):
            self._bind_path(os.fspath(schema), reserved_overrides)
        elif isinstance(schema, dict):
            self._bind_dict(schema, arch)
        else:
            raise TypeError(f"schema must be a path or dict, not {type(schema).__name__}")
        if distribution.CUDA_ONLY_SMS:
            meta = self.schema.get("_meta") or {}
            if why := distribution.advanced_refusal(
                    self._schema_arch_pin, self.schema.get("arch"),
                    meta.get("arch") if isinstance(meta, dict) else None):
                raise ValueError(why)
        # the engine the client runs (rsi_core.paths.sass_bin; its refusal names what to set)
        if not os.path.isfile(_SC.SASS_BIN):
            raise RuntimeError(_BUILD_HINT)
        # A constructor side effect callers rely on: load this schema's embedded
        # modifier order (the shared seed file lacks tokens on ~49 base names
        # per arch). Multi-schema servers disable it: the table is process-global.
        if set_modifier_order:
            SD.load_modifier_order_from_schema(self.schema)

    def _bind_path(self, path, reserved_overrides):
        """Serve the schema at `path`, through an augmented copy when reserved
        overrides apply ("auto": `reserved_overrides.json` beside it)."""
        # `_src_path` stays the pre-augmentation path: it carries the arch dir
        self._path = self._src_path = self._legality_src = os.path.realpath(path)
        # `_schema_arch` checks the schema's own key against this directory
        self._schema_arch_pin = self._dir_arch()
        if reserved_overrides == "auto":
            cand = os.path.join(os.path.dirname(self._path), _OVERRIDES_BASENAME)
            ovr = cand if os.path.isfile(cand) else None
            # a sidecar that appears later changes what a new instance serves
            self._absent_sidecar = None if ovr else cand
        else:
            ovr = os.fspath(reserved_overrides) if reserved_overrides else None
        if ovr:
            src, ovr_real = self._path, os.path.realpath(ovr)
            # stat'ed before the build, so a change during it refuses on first use, and
            # hashed once: the copy is built from exactly these bytes, which a moved stat is
            # checked against
            self._augment_idents = (_statkey_or_none(src), _statkey_or_none(ovr_real))
            self._augment_shas = (_identity.digest(src), _identity.digest(ovr_real))
            self._path = _augmented_schema_path(src, ovr_real, want=self._augment_shas)
            self._augment_src = (src, ovr_real)
            self._augment_touched = time.monotonic()   # just refreshed

    def routing_file(self):
        """The file this assembler's engine serves, when words route on it exactly as on the schema
        file, else None, so a caller can route on one engine rather than two. A plain schema file
        qualifies. An augmented copy qualifies only when its sidecar holds no overrides: fills set
        keys only the assembler reads, but overrides change `reserved_bits`, which the router ranks
        on (on sm_75 and sm_80 they move words from 2577.SYNTH_R_R_C_I to 2577.SYNTH_R_I_C_I)."""
        if self._owns_tmp:
            return None
        if self._augment_src is None:
            return self._path
        try:
            with open(self._augment_src[1]) as f:
                sidecar = json.load(f)
        except (OSError, ValueError):
            return None
        return None if not isinstance(sidecar, dict) or sidecar.get("overrides") else self._path

    def _bind_dict(self, schema, arch):
        """Serve a schema dict: spilled to a private temp file, so later mutations
        of the dict are invisible to the engine."""
        _warn_dict_spill()
        # One C-level copy, so another thread cannot change "arch" between
        # the read and the dump.
        snap = dict(schema)
        declared = snap.get("arch")
        fd, tmp = tempfile.mkstemp(prefix="sass_assemble_schema_", suffix=".json")
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(snap))
        self._schema_ident = _statkey(tmp)
        self._path = self._src_path = tmp
        self._owns_tmp = True
        self._schema = schema      # already parsed; skip the tmp re-read
        if self._arch_override is None:
            self._arch_override = declared
        # the guard's arch as spilled; later dict changes do not reach the engine
        self._schema_arch_key = schema_dir_arch(declared)
        self._schema_arch_cache = self._schema_arch_key or schema_dir_arch(arch)

    def _keep_entry_hot(self, path):
        """Refresh this assembler's shared cache entry, at most once per
        _AUGMENT_TOUCH_EVERY_S: a resident assembler resolves its path once and
        serves for hours, and the GC evicts by mtime."""
        d = _cache_dir_of(path)               # None for a private spill: no shared GC
        now = time.monotonic()
        if self._augment_src is None or d is None or now - self._augment_touched < _AUGMENT_TOUCH_EVERY_S:
            return
        self._augment_touched = now
        _touch_cache_entry(path, d)

    def _rebuilt_path(self, cause, attempted, gen):
        """Path to retry after `cause` hit `attempted`.

        Rebuild only when `cause` says the cache entry is gone (another
        process's GC evicted it); re-raise anything else. A changed `gen` means
        another thread already recovered. A failed rebuild raises
        AugmentCacheError, except SchemaChangedError, which is the instance's
        state and passes through."""
        src = self._augment_src
        if src is None:
            raise cause
        with self._augment_lock:
            if self._augment_gen != gen:
                return self._path             # another thread recovered
            if not _is_missing_augmented(cause, attempted):
                raise cause
            try:
                # the very bytes this instance read, or a refusal: never a copy of other ones
                path = _augmented_schema_path(src[0], src[1], want=self._augment_shas)
            except SchemaChangedError:
                self.schema_changed = True
                raise                         # the instance's, not the cache's
            except Exception as e:
                raise AugmentCacheError(
                    f"augmented-schema cache entry vanished and the rebuild failed: {attempted} (key: "
                    f"schema={src[0]}, overrides={src[1]}): {e}",
                    cache_path=attempted, key=src) from e
            # A rebuilt source that now models another arch is not this
            # instance's schema. A schema known to declare its arch must declare
            # it again; one known only by directory or `arch=` must not declare
            # another.
            key = self._schema_arch_key
            if key is None and self._schema is not None:
                key = schema_dir_arch(self._schema.get("arch"))    # in memory
            have = key or self._schema_arch_cache or self._schema_arch_pin
            if have:
                try:
                    with open(path) as f:
                        now = schema_dir_arch(json.load(f).get("arch"))
                except (OSError, ValueError):
                    now = None      # unreadable: the retry names that
                if now is not None and now != have and (key or now):
                    self.schema_changed = True
                    raise SchemaChangedError(
                        f"the schema at {src[0]} changed arch under a live assembler ({have} -> "
                        f"{now or 'no arch'}); construct a new SassAssembler for it")
            self._path = path
            self._augment_gen += 1
            self._augment_touched = time.monotonic()
            return self._path

    def _refuse_twice(self, path):
        """The refusal for an entry that vanished again right after a rebuild."""
        src = self._augment_src
        return AugmentCacheError(
            f"augmented-schema cache entry vanished twice: {path} (key: schema={src[0]}, overrides={src[1]})",
            cache_path=path, key=src)

    def _serve(self, fn, arg):
        """Send `arg` to this schema's resident server via `fn`.

        Another process's GC can evict the augmented schema between resolve and
        use; a vanished entry is a cache miss, rebuilt once and retried. The
        retry discriminates the same way, and an entry gone again refuses as
        AugmentCacheError."""
        self._settle()
        path, gen = self._path, self._augment_gen
        self._keep_entry_hot(path)
        try:
            return fn(path, arg)
        except (FileNotFoundError, PermissionError, RuntimeError) as e:
            path = self._rebuilt_path(e, path, gen)
        try:
            return fn(path, arg)
        except (FileNotFoundError, PermissionError, RuntimeError) as e:
            if _is_missing_augmented(e, path):
                raise self._refuse_twice(path) from e
            raise

    def _want_oracle_verify(self, oracle_verify):
        """Per-call argument, then SASS_ASSEMBLE_ORACLE_VERIFY, then the
        constructor default."""
        if oracle_verify is not None:
            return bool(oracle_verify)
        return bool(env_oracle_verify(self._oracle_verify))

    def _coverage_windows(self):
        """{vk: [(start, len, attested_value), ...]}. A sidecar arms the gate
        only when its `_meta.schema_sha256` matches the loaded schema bytes,
        looked for beside the schema, then at the in-tree copy for its arch.
        Without one every row escalates, with one notice per directory: a gate
        that no-ops on missing data passes on empty input."""
        cands = self._coverage_candidates()
        ident = self._coverage_identity(cands)
        if self._coverage_cache is not None and self._coverage_ident == ident:
            return self._coverage_cache
        want = self._loaded_sha256()
        path, got = _first_binding(
            cands, lambda doc: _sha_problem(doc, want), _coverage_warned,
            lambda why: f"sass_assemble: no sha-matching {_COVERAGE_BASENAME} for this schema ({why}) — "
                        f"EVERY assembled row escalates to oracle verification (fail-closed). Re-emit the "
                        f"sidecar against this exact schema to scope escalation to coverage-absent windows.")
        self._coverage_dark = path is None
        doc = got if path is not None else {}
        cov = {vk: [tuple(w) for w in wins] for vk, wins in (doc.get("windows") or {}).items()}
        # variants with no witnessed rows: every row of them escalates
        self._coverage_unwitnessed = frozenset(doc.get("unwitnessed") or ())
        # enum windows: a value outside the witnessed set escalates
        self._coverage_enums = {vk: [(w[0], w[1], frozenset(w[2])) for w in wins]
                                for vk, wins in (doc.get("enums") or {}).items()}
        self._coverage_cache = cov
        self._coverage_ident = ident
        return cov

    def _loaded_sha256(self):
        """sha256 of the loaded schema bytes, which every sidecar must bind; None
        when unreadable (then nothing binds). Memoized by the file's full stat, so
        a fresh process does not hash the schema again for each sidecar."""
        try:
            return _identity.digest(self._src_path)
        except OSError:
            return None

    def _coverage_candidates(self):
        beside = os.path.join(os.path.dirname(self._src_path), _COVERAGE_BASENAME)
        # pipeline schemas spell the arch the oracle way, the tree the directory way
        arch = _key_arch(self.schema)
        canonical = os.path.join(ROOT, "schemas", arch, _COVERAGE_BASENAME)
        cands = [beside]
        if arch and canonical != os.path.abspath(beside):
            cands.append(canonical)
        return cands

    def _coverage_identity(self, cands):
        """Stat identity of the schema and every sidecar candidate: a warm
        coverage map must not outlive the files it described."""
        return tuple((p, _statkey_or_none(p)) for p in [self._src_path] + list(cands))

    def _unattested_writes(self, result):
        """((start, len, produced, attested), ...) for coverage-absent windows
        holding a value the population never held."""
        ic = result["ic"]
        return tuple((s, n, (ic >> s) & ((1 << n) - 1), att)
                     for s, n, att in self._coverage_windows().get(result["vk"]) or ()
                     if ((ic >> s) & ((1 << n) - 1)) != att)

    def _coverage_escalates(self, result, forced_reuse=None, hatch=True):
        """Escalate a default-path row to oracle verification when it writes an
        unattested window value or an unvouched control value (`forced_reuse`:
        the caller's `reuse=` int). SASS_ASSEMBLE_ORACLE_VERIFY=0 disables it,
        unless `hatch` is False (offline assembly refuses instead of asking)."""
        if hatch and env_oracle_verify(None) is False:
            return False
        self._coverage_windows()
        if self._coverage_dark or result["vk"] in self._coverage_unwitnessed:
            return True
        # an enum window outside its witnessed values escalates too: one differing
        # corpus row must not vouch for the whole value space
        ic = result["ic"]
        return bool(self._unattested_writes(result)) or any(
            (ic >> s) & ((1 << n) - 1) not in vals
            for s, n, vals in self._coverage_enums.get(result["vk"]) or ()) \
            or bool(self._control_unvouched(result, forced_reuse))

    def _dir_arch(self):
        """The arch of the `schemas/<arch>/` directory the schema sits in, or None."""
        parent = os.path.basename(os.path.dirname(self._src_path))
        return parent if _ARCH_DIR_RE.match(parent) else None

    def _vocab_candidates(self):
        """Beside the schema, then the in-tree evidence file of its arch."""
        cands = [os.path.join(os.path.dirname(self._src_path), _VOCAB_BASENAME)]
        arch = self._dir_arch() or _key_arch(self.schema)
        if arch:
            cands.append(os.path.join(_VOCAB_DIR, f"{arch}.json"))
        return cands

    def _control_vocab(self):
        """The control-word vocabulary of the loaded schema bytes:
        {"variants": {vk: {field key: mask}}, "unwitnessed", "base_refused",
        "path"}, or None when no table passes `_vocab_problem` (dark: one
        warning per schema directory). Revalidated by stat identity."""
        cands = self._vocab_candidates()
        ident = self._coverage_identity(cands)
        if self._vocab_cache is not None and self._vocab_cache[0] == ident:
            return self._vocab_cache[1]
        want = self._loaded_sha256()
        try:
            schema = self.schema
            variants = set(schema.get("variants") or ()) if isinstance(schema, dict) else None
        except (OSError, ValueError):
            variants = None
        path, got = _first_binding(
            cands, lambda doc: _vocab_problem(doc, want, variants), _vocab_warned,
            lambda why: f"sass_assemble: no control-word vocabulary for this schema ({why}) — only the "
                        f"neutral control values (no barrier, no wait, no forced reuse) are vouched: every "
                        f"other row escalates to oracle verification, or refuses under "
                        f"{ORACLE_VERIFY_ENV}=0. Restore the matching control_vocab file from this release.")
        vocab = None
        self._vocab_dark = got if path is None else None
        if path is not None:
            vocab = {"variants": {vk: {k: int(v, 16) for k, v in entry.items()
                                       if k != "bodies"}
                                  for vk, entry in got["variants"].items()},
                     "unwitnessed": frozenset(got["unwitnessed"]),
                     "base_refused": frozenset(got["base_refused"]),
                     "path": path}
        self._vocab_cache = (ident, vocab)
        return vocab

    def _control_verdicts(self, result, forced_reuse=None):
        """[(field, value, `_UNVOUCHED_WHY` key)] for each control value the
        vocabulary does not vouch for, in layout order.

        Without a mask only a scoreboard field's neutral default is vouched
        (the variant's opcode bits aside); stall and yield fall to
        validate_control. Reuse is judged only when forced, since text `.reuse`
        sets the schema's reuse gate. A base-refused variant vouches nothing."""
        vals = control_values(result["ic"])
        vocab = self._control_vocab()
        vk = result["vk"]
        if vocab is None:
            state, entry = "dark", None
        elif vk in vocab["variants"]:
            state, entry = "witnessed", vocab["variants"][vk]
        elif vk in vocab["base_refused"]:
            state, entry = "base-refused", None
        else:
            state, entry = "unwitnessed", None
        keep = self._identity_bits(vk)
        out = []
        for field in _VOCAB_ORDER:
            if field == "reuse" and forced_reuse is None:
                continue
            value = vals[field]
            key = f"reuse@y{vals['yield']}" if field == "reuse" else field
            mask = entry.get(key) if entry else None
            if mask is not None:
                if not (mask >> value) & 1:
                    out.append((field, value, "refused"))
                continue
            if field in _GLOBAL_RULE_FIELDS:
                continue
            shift, width, base = _VOCAB_LAYOUT[field]
            own = (keep >> shift) & ((1 << width) - 1)
            if state == "base-refused" or value & ~own != base & ~own:
                out.append((field, value, "unprobed" if state == "witnessed" else state))
        return out

    def _control_unvouched(self, result, forced_reuse=None):
        return tuple((f, v) for f, v, _why in self._control_verdicts(result, forced_reuse))

    def _unvouched_under_hatch(self, text, result, forced_reuse=None):
        """A ControlWordUnvouchedError when verification is off and the control
        is unvouched: nothing could check it, so the row refuses."""
        if env_oracle_verify(None) is not False:
            return None
        verdicts = self._control_verdicts(result, forced_reuse)
        if not verdicts:
            return None
        try:
            arch = self.oracle_arch()
        except AssembleError:
            arch = "this arch"
        what = ", ".join(_fmt_field(f, v) for f, v, _why in verdicts)
        vocab = self._control_vocab()
        reasons = [f"{_fmt_field(f, v)}: {_UNVOUCHED_WHY[why]}" for f, v, why in verdicts]
        reasons.append("vocabulary: " + (vocab["path"] if vocab else
                                         f"{self._vocab_dark or 'none'} (see {_VOCAB_DIR})"))
        reasons.append(f"fix: a vouched value, or unset {ORACLE_VERIFY_ENV} (or pass "
                       f"oracle_verify=True) so nvdisasm can judge this word")
        return ControlWordUnvouchedError(
            f"{ORACLE_VERIFY_ENV}=0 turned the nvdisasm check off, and the "
            f"control-word vocabulary does not vouch for {what} on "
            f"{result['vk']} ({arch}); refusing to return a word nvdisasm may "
            f"refuse\n  " + "\n  ".join(reasons),
            reasons=reasons, fields={f: v for f, v, _why in verdicts},
            why={f: why for f, _v, why in verdicts}, vk=result["vk"], text=text,
            arch=arch)

    def _escalation_detail(self, out, forced_reuse=None):
        """What an escalated row writes that nobody vouched for."""
        parts = []
        wins = self._unattested_writes(out)
        if wins:
            parts.append(f"population-unexercised window(s) {wins}")
        ctl = self._control_unvouched(out, forced_reuse)
        if ctl:
            parts.append("control value(s) "
                         + ", ".join(_fmt_field(f, v) for f, v in ctl)
                         + " the control-word vocabulary does not vouch for")
        if parts:
            return " and ".join(parts)
        if self._coverage_dark:
            return "bits that no coverage sidecar of this schema attests"
        if out["vk"] in self._coverage_unwitnessed:
            return "bits of a form that no corpus row shows"
        return "a field value that no corpus row of this form shows"

    def _control_blame(self, rejected, norm_sass, is_pc_relative):
        """{key: ({field: value}, accepted_ic)} for rejected rows ([(key, text,
        result)]) whose refusal is the control word's.

        Each non-neutral barrier / wait / reuse field is reset alone and all
        together. A reset word blames the field only when nvdisasm decodes it,
        the schema routes it to the same variant and it reads back as the
        request; otherwise the body is in doubt and the row stays a schema
        defect. Costs one probe and one decode, on the failure path only."""
        plans = {}
        for key, text, r in rejected:
            ic = r["ic"]
            keep = self._identity_bits(r["vk"])
            vals = control_values(ic)
            nondef = [f for f in _SCOREBOARD_FIELDS + ("reuse",)
                      if _reset_fields(ic, (f,), keep) != ic]
            if nondef:
                plans[key] = (text, r, vals, nondef,
                              {f: _reset_fields(ic, (f,), keep) for f in nondef},
                              _reset_fields(ic, nondef, keep))
        if not plans:
            return {}
        words = sorted({w for *_x, singles, whole in plans.values()
                        for w in list(singles.values()) + [whole]})
        try:
            gold = self._oracle_decode(words)
        except OracleUnavailableError:
            return {}
        decoded = self._schema_decode([w for w in words if w in gold])
        blame = {}
        for key, (text, r, vals, nondef, singles, whole) in plans.items():
            def reads_back(w, text=text, vk=r["vk"]):
                got, dec = gold.get(w), decoded.get(w)
                return (got is not None and dec is not None and dec[0] == vk
                        and self._readback_verdict(got, text, dec[1], norm_sass,
                                                   is_pc_relative, ic=w) == "ok")
            fields = {f: vals[f] for f in nondef if reads_back(singles[f])}
            if fields:
                blame[key] = (fields, whole if reads_back(whole) else
                              next(singles[f] for f in nondef if reads_back(singles[f])))
            elif reads_back(whole):
                blame[key] = ({f: vals[f] for f in nondef}, whole)
        return blame

    def _vetoed_word(self, text, err, control, reuse):
        """The word a request the engine vetoed would have been, else None.

        A schema's `control_legality` table (every 13.5 schema has one) makes the
        engine veto a word for its control half, so no candidate comes back and
        `err` says only that nothing assembled. This builds the text again with
        the default control fields and puts the requested fields back on that
        word, for diagnosis only: the caller never returns it."""
        if (control is None and reuse is None) or not any(
                str(x).endswith(_ROUTER_VETO) for x in err.reasons or ()):
            return None
        base = self._serve(_request, {"op": "asm", "text": text, "control": None, "reuse": None})
        if not base.get("ok"):
            return None
        out = self._assembly_result(text, base)
        values = _control_fields(control) if control is not None else {}
        if reuse is not None:
            values["reuse"] = reuse
        # the variant's opcode bits, and the reuse gate the text's .reuse set (as the engine keeps it)
        gate = (self.variants.get(out["vk"]) or {}).get("reuse_gate_bit")
        keep = self._identity_bits(out["vk"]) | (out["ic"] & (1 << gate) if isinstance(gate, int) else 0)
        ic = _put_fields(out["ic"], values, keep)
        return dict(out, ic=ic) if ic != out["ic"] else None

    def _vetoed_control_refusals(self, rows, reuse, verify, offline=False):
        """{key: the named refusal} for rows [(key, text, err, control)] the
        engine vetoed for their control word; a row left out raises its `err`.

        Each vetoed word is judged as the posture would have judged it before
        the veto, and reaches nvdisasm only where that posture did: offline, the
        coverage escalation's OracleUnavailableError and no probe; under the
        escape hatch, ControlWordUnvouchedError and no probe; else, when the row
        verifies or escalates, nvdisasm's ControlWordRefusedError, in one probe
        for all rows. Anything short of a
        refusal that names the control word leaves the row out, and so does a
        failure in that row's diagnosis, which costs no other row its own: a
        diagnosis must never mask the refusal it explains."""
        found, probe = {}, []
        for key, text, err, control in rows:
            try:
                out = self._vetoed_word(text, err, control, reuse)
                if out is None:
                    continue
                if offline:
                    if self._coverage_escalates(out, forced_reuse=reuse, hatch=False):
                        found[key] = self._offline_refusal(text, out, reuse)
                    continue
                refusal = None if verify else self._unvouched_under_hatch(text, out, reuse)
                if refusal is not None:
                    found[key] = refusal
                elif verify or self._coverage_escalates(out, forced_reuse=reuse):   # never under the hatch
                    probe.append((key, text, out))
            except Exception:             # noqa: BLE001 — this row keeps its plain refusal
                continue
        found.update(self._probed_control_refusals(probe))
        return found

    def _probed_control_refusals(self, probe):
        """{key: ControlWordRefusedError} for the `probe` rows [(key, text,
        word)] nvdisasm refuses for their control word, in one probe. An
        unreachable oracle names nothing; a refusal that fails to build is
        retried row by row, so it costs only its own row."""
        if not probe:
            return {}
        try:
            bad = self._oracle_check(probe)
        except OracleUnavailableError:
            return {}
        except Exception:                 # noqa: BLE001 — one row's diagnosis broke
            if len(probe) == 1:
                return {}
            return {k: e for row in probe for k, e in self._probed_control_refusals([row]).items()}
        return {k: e for k, e in bad.items() if getattr(e, "control_refusal", False)}

    def _offline_refusal(self, text, out, reuse):
        """The OracleUnavailableError of an offline row whose bits only nvdisasm could vouch for."""
        return OracleUnavailableError(
            f"{text!r} ({out['vk']}) writes {self._escalation_detail(out, forced_reuse=reuse)}: "
            f"only nvdisasm can vouch for those bits, and this check never runs it")

    def _schema_decode(self, ics):
        """{ic: (routed variant, schema canonical text)} for the words it routes."""
        if not ics:
            return {}
        replies = self._serve(_request_batch, [
            {"op": "dec", "hex": f"{ic:032x}", "lossless": False} for ic in ics])
        return {ic: (r["vk"], r["sass"]) for ic, r in zip(ics, replies)
                if r and r.get("ok") and r.get("vk") and r.get("sass")}

    def _lossless_spelling(self, ic):
        """The schema's lossless spelling of `ic` (float immediates as
        `0f<hex>` field bits, plain FP32 aside), or None."""
        r = self._serve(_request, {"op": "dec", "hex": f"{ic:032x}", "lossless": True})
        return r.get("sass") if r and r.get("ok") else None

    def _identity_bits(self, vk):
        cache = self._identity_bits_cache
        if vk not in cache:
            schema = self.schema if isinstance(self.schema, dict) else {}
            cache[vk] = _ctrl_identity_bits((schema.get("variants") or {}).get(vk))
        return cache[vk]

    def oracle_arch(self):
        """The oracle arch token ('SM103a'): `arch=` or SASS_ASSEMBLE_ORACLE_ARCH,
        then the `schemas/<arch>/` directory, then the schema's "arch" key."""
        if self._arch_token is not None:
            return self._arch_token
        arch = (self._arch_override or os.environ.get(ORACLE_ARCH_ENV) or self._dir_arch()
                or self.schema.get("arch"))
        if not arch:
            raise OracleUnavailableError(
                f"cannot tell which architecture {self._src_path} models, so an nvdisasm probe would be "
                f"meaningless; pass arch= or set {ORACLE_ARCH_ENV}. {ORACLE_ESCAPE_HINT}")
        self._arch_token = oracle_arch_token(arch)
        return self._arch_token

    def _oracle_decode(self, ics):
        """{ic: normalized nvdisasm text} for the legal words among `ics`, from the one door
        (rsi_core.nvdisasm.words: its store, else one nvdisasm call). Failing to reach nvdisasm
        raises OracleUnavailableError, never skips; a killed or timed-out call is never read as a
        rejection."""
        try:
            from rsi_core import nvdisasm as _nvd
            from rsi_core.sass_text import norm_sass
            ics = list(ics)
            texts = _nvd.words(ics, self.oracle_arch())
        except OracleUnavailableError:
            raise
        except Exception as e:    # no nvdisasm, a failed or killed call
            raise OracleUnavailableError(
                f"oracle verification needs nvdisasm, which could not be reached "
                f"({type(e).__name__}: {e}). {ORACLE_ESCAPE_HINT}") from e
        return {ic: norm_sass(t) for ic, t in zip(ics, texts) if t}

    def _oracle_check(self, rows):
        """rows: [(key, requested_text, result_dict)] -> {key: OracleMismatchError}
        for each word nvdisasm reads differently or rejects, in one probe.

        A row passes when the oracle's text equals the request or the schema's
        canonical spelling of the bytes up to cosmetic spelling
        (`_readback_verdict`). On a branch/call/RET only the target immediate is
        masked; the word must still be legal. A `0f<hex>` literal is read
        against the schema's lossless spelling, since nvdisasm prints floats in
        the field's format."""
        if not rows:
            return {}
        try:
            from witness_contract import norm_sass      # tools/, lazy
            from rsi_core.nvdisasm import is_pc_relative
        except Exception as e:
            raise OracleUnavailableError(
                f"oracle verification needs tools/witness_contract.py (normalization) and "
                f"rsi_core.nvdisasm (the exemption for address-dependent branch targets); this "
                f"checkout cannot reach them ({type(e).__name__}: {e}). {ORACLE_ESCAPE_HINT}") from e
        gold = self._oracle_decode([r["ic"] for _k, _t, r in rows])
        # a rejected word may be refused for its control word alone (failure path only)
        blame = self._control_blame([(k, t, r) for k, t, r in rows
                                     if gold.get(r["ic"]) is None],
                                    norm_sass, is_pc_relative)
        bad = {}
        for key, text, r in rows:
            got = gold.get(r["ic"])
            if got is None and key in blame:
                fields, accepted = blame[key]
                bad[key] = self._control_refusal(text, r, fields, accepted, norm_sass)
                continue
            verdict = "mismatch" if got is None else self._readback_verdict(
                got, text, r["sass"], norm_sass, is_pc_relative, ic=r["ic"])
            if verdict == "ok":
                continue
            attrs = dict(text=text, ic=r["ic"], vk=r["vk"], schema_sass=r["sass"], oracle_sass=got,
                         arch=self.oracle_arch())
            if verdict == "reorder":
                err = OracleMismatchError(
                    f"canonical spelling reorders the request's modifier tokens or names another operand, "
                    f"value or address ({norm_sass(text)!r} -> {norm_sass(r['sass'])!r}) — nvdisasm reads "
                    f"the emitted word back as a DIFFERENT instruction; retry for an exact-readback "
                    f"candidate, and REFUSE if none exists", reasons=[], **attrs)
                err.soft_reorder = True
                err.result = r
                bad[key] = err
                continue
            head = ("nvdisasm REJECTS the bytes this text assembled to"
                    if got is None else
                    "nvdisasm reads the bytes this text assembled to DIFFERENTLY")
            note = self._nvdisasm_version_note()
            reasons = [
                f"requested : {norm_sass(text)}",
                f"bytes     : {r['ic']:032x}   (variant {r['vk']}, {attrs['arch']})",
                f"schema    : {norm_sass(r['sass'])}",
                f"nvdisasm  : {norm_sass(got) if got is not None else '<illegal encoding>'}",
                *([note] if note else []),
                ORACLE_ESCAPE_HINT,
            ]
            blame_word = ("the nvdisasm in use is not the oracle of record: see below" if note else
                          "this is a SCHEMA defect, not a syntax error")
            bad[key] = OracleMismatchError(
                f"{head} — refusing to emit silent wrong bits ({blame_word})\n  " + "\n  ".join(reasons),
                reasons=reasons, **attrs)
        return bad

    @staticmethod
    def _nvdisasm_version_note():
        """A refusal line when the nvdisasm in use is not ORACLE_CUDA_RELEASE's, else None (its banner is
        read once per process, with its identity)."""
        try:
            from rsi_core import nvdisasm as _nvd
            return nvdisasm_version_note(_nvd.identity())
        except Exception:                        # noqa: BLE001
            return None

    def _readback_verdict(self, got, text, canon, norm_sass, is_pc_relative, ic=None):
        """"ok", "reorder" or "mismatch" for nvdisasm's text `got` of word `ic`
        against the request `text`, given the schema's canonical spelling
        `canon`. Also judges the reset words of `_control_blame`.

        Cosmetic escapes run first (elided null terms, a suppressed trailing
        PT, a pc-relative target): each is the exact readback a soft retry
        would look for, so it must never be soft-flagged. A changed semantic
        modifier order is "reorder"."""
        # a comment is not part of the request
        g, t, c = norm_sass(got), norm_sass(_strip_line(text)), norm_sass(canon)
        if g == t:
            return "ok"
        if (is_pc_relative(text) or is_pc_relative(canon)) and mask_pcrel_target(g) in (
                mask_pcrel_target(t), mask_pcrel_target(c)):
            return "ok"          # differs only in the address-dependent target
        if strip_null_terms(g) == t:
            return "ok"          # differs only by null terms the request elided
        if g == strip_trailing_default_pred(t):
            return "ok"          # a trailing default PT the request spelled out
        if g == c:
            def lossless():
                spelled = None if ic is None else self._lossless_spelling(ic)
                return norm_sass(spelled) if spelled else None
            return "ok" if modifier_order_matches(t, c, lossless) else "reorder"
        return "mismatch"

    def _control_refusal(self, text, r, fields, accepted, norm_sass):
        """The ControlWordRefusedError for a word nvdisasm decodes once `fields`
        are reset to their defaults (`accepted`)."""
        arch = self.oracle_arch()
        what = ", ".join(_fmt_field(f, v) for f, v in fields.items())
        fix = ", ".join(_fmt_field(f, _VOCAB_LAYOUT[f][2]) for f in fields)
        vals = control_values(r["ic"])
        try:
            vocab = self._control_vocab()
        except Exception:                 # a diagnosis must never mask the refusal
            vocab = None
        reasons = [
            f"requested : {norm_sass(text)}",
            "control   : " + " ".join(_fmt_field(f, vals[f]) for f in _VOCAB_ORDER),
            f"bytes     : {r['ic']:032x}   (variant {r['vk']}, {arch})",
            f"decodes   : {accepted:032x}   (the same word with {fix})",
            "vocabulary: " + (vocab["path"] if vocab else
                              f"no table binds this schema; see {_VOCAB_DIR}"),
        ]
        if "reuse" in fields:
            reasons.append(f"which reuse nibbles decode depends on bit 109 (the raw "
                           f"yield bit, here {vals['yield']}; the schema's reuse "
                           f"gate) and on which operand slots hold registers")
        return ControlWordRefusedError(
            f"nvdisasm refuses this CONTROL WORD, not the instruction: "
            f"{r['vk']} on {arch} cannot carry {what}; the same instruction "
            f"decodes with {fix}\n  " + "\n  ".join(reasons),
            reasons=reasons, fields=fields, accepted_ic=accepted, text=text,
            ic=r["ic"], vk=r["vk"], schema_sass=r.get("sass"), oracle_sass=None,
            arch=arch)

    @functools.cached_property
    def legality(self):
        """The loaded LegalityTable (lazily), or None when no artifact applies."""
        opt = self._legality_opt
        if not opt:
            return None
        try:
            import sass_legality as _SL
        except ImportError:
            return None       # module not shipped (e.g. the Modal tool overlay)
        try:
            # Identity is cached apart from the per-call refusal policy, so an
            # advisory first call cannot bypass a later strict call.
            path = {} if opt == "auto" else {"path": os.fspath(opt)}
            return _SL.load(**path, schema_path=self._legality_src, verify_schema=True)
        except _SL.LegalityIdentityError as e:
            self._legality_identity_error = str(e)
            return None
        except Exception as e:                    # advisory layer: never fatal
            print(f"sass_legality: artifact unusable ({e}); assembling without "
                  f"silicon-legality advisories", file=sys.stderr)
            return None

    def _refusing(self, allow_illegal):
        """Per-call override of the instance policy (None = use the instance)."""
        return self._refuse if allow_illegal is None else not bool(allow_illegal)

    def _sm_legality(self, out, refuse):
        """Advisory for an assembled result, or None. The operand-value rules
        answer first and need no artifact, so an arch without
        silicon_legality.json is still protected."""
        lg = self.legality                      # loading it records an identity error
        identity_error = self._legality_identity_error
        if identity_error and refuse:
            raise LegalityIdentityError(identity_error, reasons=[identity_error])
        adv = self._operand_legality(out, refuse)
        if adv is None and lg is not None:
            try:
                adv = lg.advise(vk=out["vk"], text=out["sass"], ic=out["ic"],
                                vk_authoritative=True)
            except Exception:                     # malformed record: stay quiet
                return None
        if adv is not None and not (refuse and adv.get("fatal")):
            _legality_warn(adv, out["sass"])      # refusal raises with the text
        return adv

    def _operand_legality(self, out, refuse):
        """The operand-value rule verdict, or None (layer off, or no rule
        broken). Off for `legality=None` and for a schema dict under "auto"
        (the synth learners assemble placeholder texts). If the rules cannot
        load, refusing raises LegalityUnavailableError; otherwise warn once."""
        opt = self._legality_opt
        if not opt or (opt == "auto" and self._legality_src is None):
            return None
        check = _operand_rules()
        if isinstance(check, str):
            if refuse:
                raise LegalityUnavailableError(check, reasons=[check])
            _warn_legality_unavailable(check)
            return None
        return check(out["sass"], self._arch_for_advice(), vk=out["vk"])

    @functools.cached_property
    def f2fp_index(self):
        """The loaded layer index (lazily), or None when this arch has none."""
        layers = _f2fp_layers_module()
        if layers is None:
            return None
        # pipeline schemas spell the arch the oracle way, the index the directory way
        arch = _key_arch(self.schema) or schema_dir_arch(self._arch_override or "")
        if not arch:
            return None
        try:
            return layers.load_index(arch)
        except Exception:                         # pragma: no cover - defensive
            return None

    def _schema_arch(self):
        """The arch the loaded schema models ('sm_80'), for the reserved-field
        guard: its "arch" key, else its `schemas/<arch>/` directory, else
        `arch=`; "" when nothing names one. SASS_ASSEMBLE_ORACLE_ARCH never
        counts. Read once; a key that contradicts the directory refuses."""
        arch = self._schema_arch_cache
        if arch is None:
            pin = self._schema_arch_pin
            key = self._schema_arch_key = _key_arch(self.schema)
            if pin and key and key != pin:
                # not flagged `schema_changed`: a new instance would refuse alike
                raise SchemaChangedError(
                    f"the schema at {self._src_path} declares {key} but sits in a {pin} directory; the "
                    f"reserved-field guard cannot tell which arch the engine assembles for")
            arch = key or pin or schema_dir_arch(self._arch_override)
            self._schema_arch_cache = arch
        return arch

    def _sources(self):
        """(path, stat key, sha256) of each file whose bytes this instance serves, as it read them:
        the schema, or an augmented copy's two sources."""
        if self._augment_src is not None:
            return tuple(zip(self._augment_src, self._augment_idents, self._augment_shas))
        return ((self._path, self._schema_ident, self._schema_sha),)

    def _moved(self):
        """Whether a served file's stat key is not the one this instance read it at, or a
        reserved-overrides sidecar appeared beside a schema bound without one: one stat a file."""
        return (any(_statkey_or_none(p) != key for p, key, _sha in self._sources())
                or (self._absent_sidecar is not None and os.path.isfile(self._absent_sidecar)))

    def _settle(self):
        """Hold the stat keys the files have now when they hold the bytes this instance read.
        A stat that has not moved costs one stat. One that moved is hashed once, under a
        lock, for a burst of requests: the same bytes (a hard link, a touch, a second link
        removed, a rewrite with the same bytes: what moved is ctime or the inode) take the new
        keys and carry on, and a file whose stat moves again while hashed is hashed again. Other
        bytes, a schema gone, or a reserved-overrides sidecar that appeared or went, refuse every
        request until the file holds the bytes this instance read again: this instance, and every
        cache built beside it (a provenance hash, a schema snapshot), describe those bytes, so
        `schema_changed` asks its owner for a new instance. A rewrite that restores size and mtime
        still moves ctime, and the hash tells it."""
        if self._owns_tmp or (self._augment_src is None and self._schema is None):
            return                  # a private spill never changes, and nothing read holds nothing
        if not self._moved():
            return
        with _SETTLE_LOCK:
            if not self._moved():
                return              # another thread settled it
            src = self._sources()
            for _ in range(3):
                keys = [_statkey_or_none(p) for p, _k, _s in src]
                shas = [key and _digest_at(p, key) for (p, _k, _s), key in zip(src, keys)]
                if None in keys or None not in shas:
                    break
            else:   # this request only: nothing is known of the bytes yet
                raise SchemaChangedError(
                    f"the schema at {self._src_path} (or the reserved overrides beside it) could not be "
                    f"read whole: it kept changing while read, or is no regular file; the next request "
                    f"reads it again")
            sidecar = self._absent_sidecar is not None and os.path.isfile(self._absent_sidecar)
            if None in keys or sidecar or shas != [sha for _p, _k, sha in src]:
                self.schema_changed = True          # a cache of assemblers drops it
                raise SchemaChangedError(
                    f"the schema at {self._src_path} (or the reserved overrides beside it) changed on disk "
                    f"under a live assembler, which describes the bytes it read; construct a new "
                    f"SassAssembler for it")
            if self._augment_src is not None:
                self._augment_idents = tuple(keys)
            else:
                self._schema_ident = keys[0]

    def _bound_to_engine(self):
        """Refuse (SchemaChangedError) unless the engine served the very schema whose arch the
        guard reads, for the reply in hand.

        Augmented cache entries and spilled dicts never change, but a plain schema path can be
        rewritten in place and the server reloads it. So the files must still hold the bytes this
        instance read (`_settle`), and every server that answered this unit of judgement (this
        assemble, or a deferred block) must have been spawned at the stat key this instance holds:
        a server spawned while the file held other bytes, which came back since, answered for
        those. A hard link made between the reply and this judgement refuses that reply alone."""
        if self._owns_tmp:
            return
        self._settle()
        if self._augment_src is not None:
            return          # an augmented copy is named by its sources' bytes, so it never changes
        ident = self._schema_ident
        served = _SC.answered_since(self._path, _judgement_mark())
        if not served:       # a reply asked on another thread: the server the registry holds
            served = {_SC.spawn_key(self._path)} - {None}
        if ident is None or served - {ident}:
            # this reply only: the file holds the bytes read (`_settle` above), and the next request
            # gets a server spawned at its key
            raise SchemaChangedError(
                f"the schema at {self._src_path} (or the reserved overrides beside it) changed on disk under "
                f"this request, so the engine may have answered for another schema than the one whose "
                f"arch ({self._schema_arch_cache}) the reserved-field guard judges with")

    def _arch_for_advice(self):
        """`oracle_arch()`, or None: an advisory must never raise."""
        try:
            return self.oracle_arch()
        except Exception:
            return None

    def _f2fp_layers(self, out):
        """Layer-model advisory for an assembled result, or None. A render
        disagreement between the schema and the oracle map is the strongest
        signal it carries."""
        idx = self.f2fp_index
        if idx is None:
            return None
        layers = _f2fp_layers_module()          # loaded (cached): the index came from it
        try:
            v = self.variants.get(out["vk"]) or {}
            op = v.get("opcode")
            opcode_int = op.get("value") if isinstance(op, dict) else (
                op if isinstance(op, int) else None)
            ex = layers.explain_instruction(
                idx.arch, ic=out.get("ic"), vk=out["vk"],
                opcode_int=opcode_int, mnemonic=v.get("base_name"),
                rendered_text=out.get("sass"), index=idx)
        except Exception:                         # malformed record: stay quiet
            return None
        if not ex.get("available"):
            return None
        advice = layers.coupled_advice(ex)
        if ex["window"].get("render_agrees") is False:
            advice = (f"[ILLEGAL] RENDER DISAGREEMENT: Layer 0 measured {ex['window']['measured_text']!r} "
                      f"for this encoding, the schema renders {ex['alias']!r}"
                      + (f"; {advice}" if advice else ""))
        if not advice:
            return None
        return {**{k: ex[k] for k in ("arch", "variant", "matched_by", "alias", "classes",
                                      "encodings", "canonical_window_value", "axes")},
                "advice": advice, "obligation_A": ex["provenance"]["obligation_A"]}

    @_one_judgement
    def assemble(self, text, control=None, reuse=None, allow_illegal=None,
                 oracle_verify=None, offline=False):
        """Assemble one SASS line; returns {ic, vk, builder_vk, sass}.

        `vk` is the routed variant of the emitted bytes, `builder_vk` the
        template the encoder built through; they differ when the router prefers
        an alias variant. Raises AssembleError (with .reasons) when nothing
        verifies, and SmIllegalError for an encoding recorded as illegal unless
        `allow_illegal=True`, which returns an `sm_legality` advisory instead.

        `oracle_verify` (None: the env var, then the instance default, on)
        checks the bytes against nvdisasm. A schema can hold two variants that
        render one text but encode it differently, so when nvdisasm refuses a
        candidate's bytes, the call re-asks with it excluded, up to
        `_ORACLE_RETRY_CAP` rounds. Only refused rows retry; deferred blocks do
        not.

        `offline=True` never reaches nvdisasm, for a host that ships none (the
        viewer's SASS lines panel): verification is off whatever
        `oracle_verify` says, and a word that would escalate to the oracle
        raises OracleUnavailableError naming the bits only nvdisasm could vouch
        for, even under SASS_ASSEMBLE_ORACLE_VERIFY=0, never returns those
        bytes."""
        validate_control(control)          # ControlWordError, before any I/O
        if self._guard_reserved:
            self._schema_arch()            # the guard's arch, before the engine's
        verify = not offline and self._want_oracle_verify(oracle_verify)
        arb = _Arbitration()
        # Every round after the first arbitrates, and verification latches then:
        # escalation is variant-specific, so a retry candidate could otherwise
        # skip the check the first one failed.
        for round_ in range(_ORACLE_RETRY_CAP + 1):
            req = {"op": "asm", "text": text, "control": control, "reuse": reuse}
            if arb.exclude:
                req["exclude"] = arb.exclude
            r = self._serve(_request, req)
            if not r.get("ok"):
                # candidates exhausted: report the refusal; a word that reads back
                # as another instruction is not made correct by running out
                if arb.final_error() is not None:
                    raise arb.final_error()
                if round_ == 0:
                    # nvdisasm hides a trailing default PT on these forms and a
                    # schema may gate that operand (HFMA2_1C31), so no candidate
                    # takes it spelled out: retry once without it.
                    from witness_contract import norm_sass      # tools/, lazy
                    bare = strip_trailing_default_pred(norm_sass(text))
                    if bare != norm_sass(text):
                        return self.assemble(bare, control=control, reuse=reuse,
                                             allow_illegal=allow_illegal,
                                             oracle_verify=oracle_verify, offline=offline)
                err = self._assembly_result(text, r)
                raise self._vetoed_control_refusals([(0, text, err, control)], reuse, verify,
                                                    offline).get(0) or err
            out = self._assembly_result(text, r)
            if not verify and not offline:
                refusal = self._unvouched_under_hatch(text, out, reuse)
                if refusal is not None:
                    raise refusal
            escalates = (self._coverage_escalates(out, forced_reuse=reuse, hatch=False) if offline
                         else self._coverage_escalates(out, forced_reuse=reuse))
            if not (verify or round_ or escalates):
                # no oracle runs
                return self._accept(text, out, allow_illegal, verified=False)
            if offline:
                raise self._offline_refusal(text, out, reuse)
            if not round_ and _defer_row(self, text, out):
                return self._legality_gate(out, allow_illegal)    # checked at the block's exit
            bad = self._check_one(text, out, reuse, verify, arb.soft_err)
            if not bad:
                return self._accept(text, out, allow_illegal, verified=True)
            if getattr(bad[0], "control_refusal", False):
                raise bad[0]               # every candidate carries the same control word
            arb.note(bad[0])
            if not arb.retry_with(r.get("cand") or r.get("builder_vk"), round_):
                break                      # no retry capability / no progress
        raise arb.final_error()            # an oracle-confirmed mismatch fails closed

    def _check_one(self, text, out, reuse, verify, soft_err):
        """{0: refusal} when nvdisasm reads `out` differently, else {}. An unreachable
        oracle refuses: verification was asked for, or the row escalated."""
        try:
            return self._oracle_check([(0, text, out)])
        except OracleUnavailableError as e:
            if soft_err is not None:
                # a dead oracle on a retry cannot turn a confirmed order mismatch
                # into an accept
                raise soft_err
            if verify:
                raise
            raise OracleUnavailableError(
                f"{text!r} writes {self._escalation_detail(out, forced_reuse=reuse)} of {out['vk']} — only "
                f"nvdisasm can vouch for those bits and it is unreachable; refusing to emit unverified "
                f"bytes. THE REMEDY is restoring the oracle: {e}") from e

    def _accept(self, text, out, allow_illegal, verified):
        """The legality-gated result once the elision and hidden-span checks pass
        (`verified`: nvdisasm read the bytes back; the readback cannot see hidden
        reserved spans)."""
        errs = self._elision_errors([(0, text, out, verified)])
        if errs:
            raise errs[0]
        return self._legality_gate(out, allow_illegal)

    def _elision_errors(self, rows):
        """{position: error} for rows (position, text, result, verified): the
        elision guard where no oracle answered, else a left-out source operand (no
        readback sees it), and last on every path a hidden constant span."""
        errs = {}
        for pos, text, out, verified in rows:
            elided = _elision_judgement(text, out, self.variants)
            err = elided if elided is not None and not verified else elided_source_refusal(text, out)
            if err is not None:
                errs[pos] = err
        arch = self._schema_arch() if rows and self._guard_reserved else ""
        if arch:
            self._bound_to_engine()
        for pos, text, out, verified in (rows if arch else ()):
            if pos not in errs:
                # the table is read here so callers that swap
                # sass_assemble.RESERVED_FIELDS (analysis/ b6 checks) still reach it
                e = reserved_field_error(text, out, arch, verified=bool(verified),
                                          table=RESERVED_FIELDS)
                if e is not None:
                    errs[pos] = e
        return errs

    def _assembly_result(self, text, reply):
        """Translate the native reply without deciding scalar/batch policy."""
        reply = reply or {}
        if reply.get("ok"):
            return {"ic": int(reply["ic"], 16), "vk": reply["vk"],
                    "builder_vk": (reply.get("builder_vk") or reply.get("cand")
                                   or reply["vk"]), "sass": reply["sass"]}
        error = reply.get("error", f"could not assemble {text!r}")
        return AssembleError(error + _no_writer_note(reply.get("reasons"))
                             + self._unknown_mnemonic_note(error, text)
                             + _f2fp_error_note(self.f2fp_index, text),
                             list(reply.get("reasons") or []))

    def _legality_gate(self, out, allow_illegal, *, f2fp_advisory=True,
                       context=None):
        """Silicon-legality advisory or refusal on the final result, after any
        oracle-arbitrated retry."""
        refuse, arch = (context if context is not None else
                        (self._refusing(allow_illegal), self._arch_for_advice()))
        ur = _ur_silicon(out.get("sass"), arch)
        if ur is not None:
            # Names the registers for probe harnesses that build exactly this word; the operand
            # rule uniform-register-file refuses it below unless allow_illegal.
            out["ur_range"] = ur
        f2fp = self._f2fp_layers(out) if f2fp_advisory else None
        if f2fp is not None:
            # Advisory only: the layer map was measured against the campaign's
            # own schema generation.
            out["f2fp_layers"] = f2fp
            _f2fp_warn(f2fp["advice"], f2fp["variant"], out["sass"])
        adv = self._sm_legality(out, refuse=refuse)
        if adv is not None:
            out["sm_legality"] = adv
            if refuse and adv.get("fatal"):
                raise SmIllegalError(_illegal_msg(adv, out["sass"]),
                                     legality=adv, result=out)
        if ur is not None and (adv or {}).get("rule") != "uniform-register-file":
            _ur_warn(ur, out["sass"])         # the rule's own warning already named it
        return out

    @_one_judgement
    def assemble_batch(self, texts, control=None, reuse=None,
                       allow_illegal=None, oracle_verify=None, *, controls=None):
        """Assemble many SASS lines in one pipelined sweep.

        Returns a list aligned with `texts`: result dicts, or the AssembleError
        the serial call would raise (SmIllegalError included), so one bad row
        never costs the batch. A server that dies mid-batch is respawned and
        the unanswered tail re-sent. Oracle verification is one batched probe
        for the sweep. `controls` gives one control dict per text instead of
        the shared `control`; every retry keeps its row's control."""
        controls = self._row_controls(texts, control, controls)
        if self._guard_reserved and texts:
            self._schema_arch()            # the guard's arch, before the engine's
        raw = self._serve(_assembly_batch,
                          [{"op": "asm", "text": t, "control": c,
                            "reuse": reuse} for t, c in zip(texts, controls)])
        out = [self._assembly_result(t, r) for t, r in zip(texts, raw)]
        cands = [_candidate(r) for r in raw]
        want = self._want_oracle_verify(oracle_verify)
        vetoed = [(i, texts[i], o, controls[i]) for i, o in enumerate(out) if isinstance(o, AssembleError)]
        for i, refusal in self._vetoed_control_refusals(vetoed, reuse, want).items():
            out[i] = refusal
        if not want:
            for i, o in enumerate(out):
                refusal = self._unvouched_under_hatch(texts[i], o, reuse) if isinstance(o, dict) else None
                if refusal is not None:
                    out[i] = refusal
        pending = [i for i, o in enumerate(out)
                   if isinstance(o, dict) and (want or self._coverage_escalates(o, forced_reuse=reuse))]
        checked = set(pending)          # rows the oracle answers for
        if pending:
            self._arbitrate_rows(texts, controls, reuse, out, cands, pending, want)
        errs = self._elision_errors([(i, texts[i], o, bool(want or i in checked))
                                     for i, o in enumerate(out) if isinstance(o, dict)])
        for i, e in errs.items():
            out[i] = e
        context = (self._refusing(allow_illegal), self._arch_for_advice())
        for i, o in enumerate(out):
            if isinstance(o, dict):
                try:
                    # Batch historically omits the scalar F2FP layer advisory.
                    out[i] = self._legality_gate(o, allow_illegal,
                                                 f2fp_advisory=False,
                                                 context=context)
                except (LegalityIdentityError, LegalityUnavailableError,
                        SmIllegalError) as error:
                    out[i] = error
        return out

    @staticmethod
    def _row_controls(texts, control, controls):
        """One validated control dict (or None) per text."""
        validate_control(control)
        if controls is None:
            return [control] * len(texts)
        controls = list(controls)
        if control is not None or len(controls) != len(texts):
            raise ValueError("controls must match texts, without a shared control")
        for row_control in controls:
            validate_control(row_control)
        return controls

    def _arbitrate_rows(self, texts, controls, reuse, out, cands, pending, want):
        """Oracle-check the `pending` rows of `out` in one probe per round, re-asking
        only the refused rows with their candidate excluded (see assemble()). A row
        whose candidates run out keeps its first refusal, the diagnosis of the
        preferred encoding. Fills `out` in place."""
        arbs = {}
        for round_ in range(_ORACLE_RETRY_CAP + 1):
            try:
                bad = self._oracle_check([(i, texts[i], out[i]) for i in pending])
            except OracleUnavailableError as e:
                if round_:
                    # Retry probes are best-effort: resolve each retried row from
                    # its round-1 verdict, which refuses.
                    for i in pending:
                        out[i] = arbs[i].final_error()
                    return
                if want:
                    raise
                raise OracleUnavailableError(
                    f"coverage escalation: some rows write into population-unexercised windows or carry "
                    f"control values the control-word vocabulary does not vouch for, and the oracle is "
                    f"unreachable; refusing to emit unverified bytes. THE REMEDY is restoring the oracle: "
                    f"{e}") from e
            retry = []
            for i, err in bad.items():
                if getattr(err, "control_refusal", False):
                    out[i] = err         # a refused control word: no candidate helps
                    continue
                arb = arbs.setdefault(i, _Arbitration())
                arb.note(err)
                if arb.retry_with(cands[i], round_):
                    retry.append(i)
                else:
                    out[i] = arb.final_error()
            if not retry:
                return
            raw = self._serve(
                _assembly_batch,
                [{"op": "asm", "text": texts[i], "control": controls[i],
                  "reuse": reuse, "exclude": arbs[i].exclude} for i in retry])
            pending = []
            for i, r in zip(retry, raw):
                if r and r.get("ok"):
                    out[i] = self._assembly_result(texts[i], r)
                    cands[i] = _candidate(r)
                    pending.append(i)
                else:                       # candidates exhausted
                    out[i] = arbs[i].final_error()

    def route(self, ic):
        """Variant key the router assigns to a 128-bit word, or None."""
        r = self._serve(_request, {"op": "dec", "hex": f"{ic:032x}", "lossless": False})
        return r.get("vk") if r.get("ok") else None

    def parse(self, text):
        """Parse one SASS line into the Rust parser's grammar tree:

            {"base_name": str,
             "predicate": {"ident": str, "negated": bool} | None,
             "modifiers": [str, ...],
             "operands": [node, ...]}

        Each operand node carries a "class" (Reg / IntImm / FloatImm / Addr /
        ConstMem / Desc / Tmem / Attr) and its fields. Raises AssembleError on
        a parse failure; the schema is not consulted."""
        r = self._serve(_request, {"op": "parse", "text": text})
        if not r.get("ok"):
            raise AssembleError(r.get("error", f"could not parse {text!r}"))
        return r["inst"]

    def _unknown_mnemonic_note(self, error, text):
        """Only a zero-candidate refusal pays for the lazy schema parse."""
        if _ZERO_CANDIDATES not in (error or ""):
            return ""
        try:
            schema = self.schema
            names = {v.get("base_name") for v in (schema.get("variants") or {}).values()
                     if isinstance(v, dict)}
            arch = schema.get("arch") or ""
        except Exception:                                 # noqa: BLE001 - words only
            return ""
        return _unknown_mnemonic_note(error, text, names - {None}, arch)

    @property
    def schema(self):
        """The parsed schema dict, loaded lazily; assemble/route never need it."""
        if self._schema is None:
            path, gen = self._path, self._augment_gen
            try:
                read = self._load_schema(path)
            except (FileNotFoundError, PermissionError) as e:
                # a concurrent cache GC evicted the augmented file, or a read jail holds an older
                # inode of it: rebuild (_rebuilt_path re-raises anything else)
                path = self._rebuilt_path(e, path, gen)
                try:
                    read = self._load_schema(path)
                except (FileNotFoundError, PermissionError) as e2:
                    raise self._refuse_twice(path) from e2
            with _SETTLE_LOCK:      # one read's parse, stat key and sha256, the first one held
                if self._schema is None:
                    self._schema_ident, self._schema_sha, self._schema = read
        return self._schema

    def _load_schema(self, path):
        """(stat key, sha256, parse) of the schema at `path`: the parse is read-only (it is shared
        through `_PARSED`), and the stat key is None when the file changed during the read."""
        hit = _parsed_get(path, _identity.file_sig(path))
        if hit is not None:
            return hit
        before = _statkey(path)
        # an augmented cache entry opens as one (_open_entry: a FIFO or a lease at the path never
        # hangs it, and anything but a regular file counts as gone); a plain schema as any file
        with (_open_entry(path) if self._augment_src is not None else open(path, "rb")) as f:
            opened = os.fstat(f.fileno())
            data = f.read()
            read = os.fstat(f.fileno())
        sha = hashlib.sha256(data).hexdigest()
        schema = _parsed_by_sha(sha)
        if schema is None:
            schema = json.loads(data, object_hook=_frozen_object)
        # the identity holds only when the file read is the one the path named before and after
        try:
            now = os.stat(path)
        except OSError:
            now = None
        same = now is not None and os.path.samestat(opened, now)
        ident = before if same and _statkey_or_none(path) == before else None
        sig = _identity.stat_sig(opened)
        if ident is not None and _identity.stat_sig(read) == sig == _identity.stat_sig(now):
            _parsed_put(path, sig, before, sha, schema)
        return ident, sha, schema

    @property
    def variants(self):
        return self.schema["variants"]

    def __del__(self):
        if getattr(self, "_owns_tmp", False):
            try:
                drop_server(self._path)
                os.unlink(self._path)
            except Exception:  # noqa: BLE001,S110 - a finalizer must not raise; the spill is a temp file
                pass


def load(schema_path, **kw):
    """SassAssembler from a schema.json path; kwargs go to the constructor."""
    return SassAssembler(schema_path, **kw)


# Read by tests and core/tests/record_goldens.py as sass_assemble.<name>.
_DEFAULT_CONTROL = {name: default for name, _s, _w, default in _CONTROL_FIELDS}


# Read by analysis/silicon_latency, sass_vtrace and tests as sass_assemble.<name>.
def control_word(c):
    """Bits 105-121 of a control dict; a missing field takes its default, other
    keys are ignored. ControlWordError (a ValueError) as `_control_fields`."""
    vals = _control_fields(c)
    return sum(vals[name] << shift for name, shift, _w, _d in _CONTROL_FIELDS)


_USAGE = (
    "usage: sass_assemble.py [flags] <schema.json> '<SASS line>' [...]\n"
    "  --sched[=MODE]     schedule the whole sequence with sass_sched (stall, yield and the\n"
    "                     scoreboards) instead of the static control fields. MODE: nvidia_mimicry\n"
    "                     (default since release K; it was conservative), conservative, exact\n"
    "                     or ultraslow; ',nobarriers' keeps the\n"
    "                     scoreboard fields and names\n"
    "                     each dependency they miss. SASS_ASSEMBLE_SCHED=1 turns it on. Needs the\n"
    "                     artifact bundle: SASS_SCHED_DATA, else scheduler/.\n"
    f"  --no-oracle-verify skip the nvdisasm read-back of the bytes ({ORACLE_VERIFY_ENV}=0), the\n"
    "                     check that catches a wrong schema; --oracle-verify forces it on.\n"
    "  --allow-illegal    emit an encoding silicon_legality.json records as illegal (refused by\n"
    "                     default), with a warning; --no-legality skips the check. It is\n"
    "                     text-keyed: a control-word-dependent illegality is not caught.\n"
    "  --suggest[=K]      on a refusal, print up to K (default 3) oracle-verified repairs")


class _CliOptions:
    """The CLI's options; a flag sets one on the instance over its class default.
    Not a dataclass: scripts/parity_check.py loads this file outside sys.modules,
    where @dataclass fails on the string annotations."""
    sched_mode: "str | None" = None
    sched_barriers: bool = True
    oracle_verify: "bool | None" = None
    legality: "str | None" = "auto"
    allow_illegal: "bool | None" = None
    suggest_k: int = 0                # 0 = --suggest off
    help: bool = False


#: flag -> (option, value); --strict-legality is the default now, kept for compat
_CLI_SWITCHES = {
    "--suggest": ("suggest_k", 3),
    "--strict-legality": ("allow_illegal", False),
    "--allow-illegal": ("allow_illegal", True),
    "--no-legality": ("legality", None),
    "--oracle-verify": ("oracle_verify", True),
    "--no-oracle-verify": ("oracle_verify", False),
    "-h": ("help", True), "--help": ("help", True),
}


_DEFAULT_SCHED = object()   # --sched without a mode (or SASS_ASSEMBLE_SCHED=1): the default preset


def _parse_cli(argv):
    """(options, positional args) from the leading flags, or an exit code after
    printing why. SASS_ASSEMBLE_SCHED sets the default --sched mode."""
    o = _CliOptions()
    env = os.environ.get("SASS_ASSEMBLE_SCHED") or None
    o.sched_mode = _DEFAULT_SCHED if env in ("1", "true", "yes") else env
    argv = list(argv)
    while argv and argv[0].startswith("-") and argv[0] != "-":
        a = argv.pop(0)
        if a in _CLI_SWITCHES:
            setattr(o, *_CLI_SWITCHES[a])
        elif a.startswith("--suggest="):
            try:
                o.suggest_k = max(1, min(10, int(a.split("=", 1)[1])))
            except ValueError:
                print(f"--suggest: {a.split('=', 1)[1]!r} is not a count", file=sys.stderr)
                return 2
        elif a == "--sched":
            # the next word is the spec only when it names a mode
            nxt = argv[0] if argv else ""
            o.sched_mode = argv.pop(0) if nxt.split(",")[0] in _SCHED_WORDS else _DEFAULT_SCHED
        elif a.startswith("--sched="):
            o.sched_mode = a.split("=", 1)[1]
        else:
            print(f"unknown flag {a!r} (try --help)", file=sys.stderr)
            return 2
    if o.sched_mode is _DEFAULT_SCHED:
        # the global level (KG_SCHED_DEFAULT) first; the notice only when the built-in default runs,
        # never when a named mode later on the line wins
        try:
            chosen = sched_presets.global_default(allowed=_SCHED_PRESETS)
        except sched_presets.SchedSpellingError as e:
            print(f"--sched: {e}", file=sys.stderr)
            return 2
        if chosen is None:
            print(f"sass_assemble --sched: {sched_presets.DEFAULT_CHANGE_NOTICE} (--sched=conservative)",
                  file=sys.stderr)
        o.sched_mode = chosen.spelling if chosen else sched_presets.DEFAULT
    if o.sched_mode is not None:
        try:
            o.sched_mode, o.sched_barriers = _parse_sched_spec(o.sched_mode)
        except ValueError as e:
            print(f"--sched: {e}", file=sys.stderr)
            return 2
    return o, argv


def _print_suggestions(asm, k, text, err, cache: list) -> None:
    """--suggest: up to `k` ranked oracle-verified repairs of a refused line on stderr
    (tools/suggest.py; `cache` keeps its Suggester). nvdisasm reading the bytes as
    the author's own text blames the schema: never printed as "did you mean"."""
    try:
        if not cache:
            import suggest                 # lazy: --suggest only, and it imports this module
            cache.append(suggest.Suggester(assembler=asm))
        pay = cache[0].suggest(text, k=k, strict_error=err)
        for e in pay.get("encodes_input") or []:
            print(f"   = your text is nvdisasm-canonical for {e['ic_hex']} ({e['vk']}) — SCHEMA WRITER "
                  f"DEFECT, not a syntax error; internal spelling {e['schema_spelling']!r}", file=sys.stderr)
        for s in pay.get("suggestions") or []:
            mark = ("  [CONFIRM: changes " + "/".join(s["semantic_delta"]["categories"]) + "]"
                    if s.get("risk") == "semantic" else "")
            print(f"   ? did you mean: {s['text']}   ({s['ic_hex']}, {s['vk']}, {s['verify']})"
                  f"{mark}", file=sys.stderr)
            for e in s.get("edits") or []:
                print(f"       {e}", file=sys.stderr)
        for key, label in (("unsupported_context", "unsupported context"), ("abstain", "abstaining")):
            if pay.get(key):
                print(f"   ! {label}: {pay[key]['finding']}", file=sys.stderr)
        for d in pay.get("diagnosis") or []:
            print(f"   ! {d['kind']} '{d['token']}': {d['finding']}", file=sys.stderr)
    except Exception as e:     # noqa: BLE001 - an advisory layer never masks the FAIL
        print(f"   (--suggest failed: {type(e).__name__}: {e})", file=sys.stderr)


def _main(argv):
    parsed = _parse_cli(argv)
    if isinstance(parsed, int):
        return parsed
    o, args = parsed
    if o.help or len(args) < 2:
        print(_USAGE)
        return 0 if o.help else 2
    schema_path, texts = args[0], args[1:]
    if not os.path.isfile(schema_path):
        print(f"error: schema not found: {schema_path}", file=sys.stderr)
        return 2
    asm = SassAssembler(schema_path, legality=o.legality, allow_illegal=o.allow_illegal)
    suggester: list = []
    rc, results = 0, []
    # one pipelined sweep and, unless --no-oracle-verify, one batched probe
    for text, r in zip(texts, asm.assemble_batch(texts, oracle_verify=o.oracle_verify)):
        if isinstance(r, AssembleError):
            rc = 1
            print(f"FAIL: {r}", file=sys.stderr)
            if not isinstance(r, OracleMismatchError):   # its detail IS the message
                for why in r.shown_reasons[:8]:
                    print(f"   - {why}", file=sys.stderr)
            if o.suggest_k:
                _print_suggestions(asm, o.suggest_k, text, r, suggester)
            continue
        if o.sched_mode is None:
            print(f"{r['ic']:032x}  {r['vk']:32s}  {r['sass']}")
        results.append(r)
    if o.sched_mode is None:
        return rc
    if rc:
        # the predictor needs the complete sequence
        print("--sched: refusing to schedule a partial sequence (assembly failures above)", file=sys.stderr)
        return rc
    words = print_schedule([r["ic"] for r in results], [r["sass"] for r in results],
                           o.sched_mode, o.sched_barriers, asm.schema.get("arch"),
                           vks=[r["vk"] for r in results])
    return 0 if words is not None else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
