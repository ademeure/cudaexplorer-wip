"""The assembler's refusals. Every one subclasses AssembleError, so a
fail-closed caller keeps refusing."""

# regen-rs marks a reason from its retry round with this (repair.rs)
_DEDUP_RETRY = "dedup-retry: "


class AssembleError(ValueError):
    """text could not be assembled; .reasons lists per-candidate failures."""

    def __init__(self, msg, reasons=None):
        super().__init__(msg)
        # Engine retry rounds repeat each reason, sometimes prefixed
        # `dedup-retry: `; keep each once (its first spelling), in order.
        first = {}
        for why in reasons or []:
            first.setdefault(why.replace(_DEDUP_RETRY, "", 1) if isinstance(why, str) else why, why)
        self.reasons = list(first.values())

    @property
    def shown_reasons(self):
        """Reasons the message does not already contain."""
        msg = str(self)
        return [r for r in self.reasons if not (isinstance(r, str) and r and r in msg)]


class LegalityIdentityError(AssembleError):
    """The configured legality gate cannot use mismatched evidence."""


class LegalityUnavailableError(AssembleError):
    """The legality layer is on but tools/sass_legality.py cannot be loaded,
    so no row is known safe."""


class ElidedOperandError(AssembleError):
    """The assembler bound a written operand to a later slot instead of a null
    slot it could fill (`UIADD3.X UR59, UP0, !UPT`). Spell every operand out."""


class ReservedFieldError(AssembleError):
    """The word holds a hidden constant span (no text shows it, nvdisasm does
    not print it) otherwise than nvcc writes it; `RESERVED_FIELDS`
    lists them. `.result` holds the refused word. An instance built with
    `reserved_overrides=None` is not guarded: the sidecar producers need the
    raw bytes."""

    def __init__(self, msg, reasons=None, result=None):
        super().__init__(msg, reasons)
        self.result = result


class SchemaChangedError(AssembleError):
    """The schema file holds other bytes than this instance read, or is gone:
    construct a new SassAssembler (`schema_changed` is then True). A stat change
    with the same bytes (a hard link, a touch) is no change; a reply whose
    engine server was spawned at another stat key refuses alone."""


class SmIllegalError(AssembleError):
    """The encoding assembled but is known to be rejected by the SM or
    by nvdisasm. `.legality` holds the evidence and `.result` the word that
    would have been returned."""

    def __init__(self, msg, legality=None, result=None):
        super().__init__(msg, [(legality or {}).get("advice")] if legality else [])
        self.legality, self.result = legality or {}, result
        for f in ("status", "error_class", "experiment", "evidence", "arch",
                  "silicon", "variant_key"):
            setattr(self, f, self.legality.get(f))


class OracleMismatchError(AssembleError):
    """The assembler built bytes, but nvdisasm reads them differently or
    rejects them: the schema is wrong about a field.

    Attributes: .text, .ic, .vk, .schema_sass, .oracle_sass (None when nvdisasm
    rejects the word), .arch."""

    def __init__(self, msg, reasons=None, text=None, ic=None, vk=None,
                 schema_sass=None, oracle_sass=None, arch=None):
        super().__init__(msg, reasons)
        self.text, self.ic, self.vk, self.arch = text, ic, vk, arch
        self.schema_sass, self.oracle_sass = schema_sass, oracle_sass


class ControlWordRefusedError(OracleMismatchError):
    """nvdisasm refuses the word because of its control word: resetting the
    named fields (barrier, wait, reuse) makes the same bytes decode. Never a
    schema defect and never retried on another candidate.

    Extra attributes: .fields ({field: refused raw value}), .accepted_ic."""

    control_refusal = True

    def __init__(self, msg, reasons=None, fields=None, accepted_ic=None, **kw):
        super().__init__(msg, reasons, **kw)
        self.fields, self.accepted_ic = dict(fields or {}), accepted_ic


class ControlWordUnvouchedError(AssembleError):
    """Verification is off (SASS_ASSEMBLE_ORACLE_VERIFY=0) and the word carries
    a control value the vocabulary does not vouch for, so nothing can check it.
    The escape hatch turns verification off, never this gate.

    Attributes: .fields, .why ({field: `_UNVOUCHED_WHY` key}), .vk, .text, .arch.
    Deliberately no .ic."""

    def __init__(self, msg, reasons=None, fields=None, why=None, vk=None,
                 text=None, arch=None):
        super().__init__(msg, reasons)
        self.fields, self.why = dict(fields or {}), dict(why or {})
        self.vk, self.text, self.arch = vk, text, arch


class OracleUnavailableError(AssembleError):
    """Oracle verification was requested but nvdisasm could not be run. No
    bytes are returned unverified; the message names the escape hatch."""


class ControlWordError(AssembleError):
    """The caller's `control` dict cannot be encoded as asked: an unknown
    field, a non-int, a value out of range, or yield=1 with stall=0 or >=12.
    Raised before any candidate is tried."""


class ElidedSourceError(ElidedOperandError):
    """The request left out a source the assembler filled with a null: sm_80
    `DFMA R4, R2, R6` came back as `DFMA R4, R2, URZ, R6`, which nvdisasm reads
    back without complaint. Only a discarded destination may be left out."""


class AugmentCacheError(RuntimeError):
    """The shared augmented-schema cache cannot serve or rebuild an entry.
    An evicted entry is only a cache miss; this is a failed rebuild, or a
    rebuilt entry vanishing again before use."""

    def __init__(self, msg, cache_path=None, key=None):
        super().__init__(msg)
        self.cache_path, self.key = cache_path, key
