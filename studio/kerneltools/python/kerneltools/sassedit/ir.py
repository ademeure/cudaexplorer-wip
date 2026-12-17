"""Typed intermediate representation (RowIR, KernelDoc) for SASS program editing."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from typing import Callable, Iterable, NewType, Optional, Sequence

RowId = NewType("RowId", int)


class RowAttrs(IntFlag):
    """Typed bitflags summarizing row attribute markers for O(1) checks."""

    NONE = 0
    SCHED_PENDING = 1 << 0
    PIN = 1 << 1
    NOSEAM = 1 << 2
    EXIT = 1 << 3
    YIELD0 = 1 << 4
    YIELD1 = 1 << 5
    HAS_BRTGT = 1 << 6
    HAS_BRTGT_REL = 1 << 7
    HAS_COPYOF = 1 << 8
    HAS_RAW = 1 << 9
    HAS_SRC = 1 << 10
    HAS_JTCOPY = 1 << 11

    @classmethod
    def from_str(cls, attr_text: str) -> "RowAttrs":
        if not attr_text:
            return cls.NONE
        flags = cls.NONE
        for raw in attr_text.replace("+", ",").split(","):
            item = raw.strip()
            if not item:
                continue
            if item == "SCHED":
                flags |= cls.SCHED_PENDING
            elif item == "PIN":
                flags |= cls.PIN
            elif item == "NOSEAM":
                flags |= cls.NOSEAM
            elif item in ("EXIT", "EXIT_INSTR_OFFSETS"):
                flags |= cls.EXIT
            elif item == "YIELD0":
                flags |= cls.YIELD0
            elif item == "YIELD1":
                flags |= cls.YIELD1
            elif item.startswith("BRTGT=@"):
                flags |= cls.HAS_BRTGT_REL
            elif item.startswith("BRTGT="):
                flags |= cls.HAS_BRTGT
            elif item.startswith("COPYOF="):
                flags |= cls.HAS_COPYOF
            elif item.startswith("RAW="):
                flags |= cls.HAS_RAW
            elif item.startswith("SRC="):
                flags |= cls.HAS_SRC
            elif item.startswith(("JTCOPY=", "JTLANDING=", "JTRUN=")):
                flags |= cls.HAS_JTCOPY
        return flags


@dataclass(frozen=True, slots=True)
class BranchTarget:
    """Symbolic branch anchor attached to an inserted or retargeted row."""

    kind: str  # "origin" | "rel"
    origin_pc: Optional[int] = None
    delta_rows: Optional[int] = None
    sha8: Optional[str] = None

    @classmethod
    def from_attr_str(cls, attr_text: str) -> Optional["BranchTarget"]:
        if "BRTGT=" not in attr_text:
            return None
        for raw in attr_text.replace("+", ",").split(","):
            item = raw.strip()
            if item.startswith("BRTGT=@"):
                delta_s, sep, sha8 = item[7:].partition(":")
                if sep:
                    try:
                        return cls(kind="rel", delta_rows=int(delta_s, 10), sha8=sha8)
                    except ValueError:
                        return None
            elif item.startswith("BRTGT="):
                try:
                    return cls(kind="origin", origin_pc=int(item[6:], 0))
                except ValueError:
                    return None
        return None


def _parse_origin_pc(origin: str) -> Optional[int]:
    if origin == "new":
        return None
    return int(origin, 0)


class RowIR:
    """Slotted representation of one SASS instruction row inside a KernelDoc."""

    __slots__ = ("id", "word", "origin_pc", "origin", "attrs_text", "flags", "decoded", "branch_target")

    def __init__(
        self,
        row_id: RowId,
        word: int,
        origin: str,
        attrs_text: str = "",
        *,
        decoded: Optional[str] = None,
        flags: Optional[RowAttrs] = None,
        branch_target: Optional[BranchTarget] = None,
    ) -> None:
        self.id = row_id
        self.word = int(word)
        self.origin = origin
        if origin == "new":
            self.origin_pc = None
        elif origin.startswith("0x"):
            self.origin_pc = int(origin, 16)
        else:
            self.origin_pc = int(origin, 0)
        self.attrs_text = attrs_text
        if flags is not None:
            self.flags = flags
        elif not attrs_text:
            self.flags = RowAttrs.NONE
        else:
            self.flags = RowAttrs.from_str(attrs_text)
        self.decoded = decoded
        self.branch_target = (
            BranchTarget.from_attr_str(attrs_text)
            if branch_target is None and (self.flags & (RowAttrs.HAS_BRTGT | RowAttrs.HAS_BRTGT_REL))
            else branch_target
        )

    def copy(self) -> "RowIR":
        return RowIR(
            self.id,
            self.word,
            self.origin,
            self.attrs_text,
            decoded=self.decoded,
            flags=self.flags,
            branch_target=self.branch_target,
        )

    def set_word(self, word: int, *, decoded: Optional[str] = None, keep_decoded: bool = False) -> None:
        new_word = int(word)
        if new_word != self.word:
            self.word = new_word
            if decoded is not None:
                self.decoded = decoded
            elif not keep_decoded:
                self.decoded = None
        elif decoded is not None:
            self.decoded = decoded

    def set_attrs(self, attrs_text: str) -> None:
        self.attrs_text = attrs_text
        self.flags = RowAttrs.from_str(attrs_text)
        self.branch_target = (
            BranchTarget.from_attr_str(attrs_text)
            if (self.flags & (RowAttrs.HAS_BRTGT | RowAttrs.HAS_BRTGT_REL))
            else None
        )


class KernelDoc:
    """Mutable, transactional document of RowIR instructions supporting O(N) splice and incremental decode."""

    __slots__ = ("rows", "labels", "source_meta", "_next_id")

    def __init__(
        self,
        rows: Optional[list[RowIR]] = None,
        *,
        labels: Optional[dict[str, int]] = None,
        source_meta: Optional[dict[str, str]] = None,
        next_id: int = 0,
    ) -> None:
        self.rows: list[RowIR] = rows if rows is not None else []
        self.labels: dict[str, int] = dict(labels) if labels else {}
        self.source_meta: dict[str, str] = dict(source_meta) if source_meta else {}
        self._next_id = next_id

    def alloc_id(self) -> RowId:
        rid = RowId(self._next_id)
        self._next_id += 1
        return rid

    def make_row(
        self,
        word: int,
        origin: str = "new",
        attrs_text: str = "",
        *,
        decoded: Optional[str] = None,
    ) -> RowIR:
        return RowIR(self.alloc_id(), word, origin, attrs_text, decoded=decoded)

    @classmethod
    def from_lists(
        cls,
        words: Sequence[int],
        origins: Sequence[str],
        attrs: Sequence[str],
        *,
        labels: Optional[dict[str, int]] = None,
        source_meta: Optional[dict[str, str]] = None,
        decoded: Optional[Sequence[Optional[str]]] = None,
    ) -> "KernelDoc":
        if not (len(words) == len(origins) == len(attrs)):
            raise ValueError("words, origins, and attrs must have the same length")
        if decoded is not None and len(decoded) != len(words):
            raise ValueError("decoded length must match words length")
        rows: list[RowIR] = [
            RowIR(
                RowId(i),
                w,
                o,
                a,
                decoded=decoded[i] if decoded is not None else None,
            )
            for i, (w, o, a) in enumerate(zip(words, origins, attrs))
        ]
        return cls(rows, labels=labels, source_meta=source_meta, next_id=len(rows))

    def to_lists(self) -> tuple[list[int], list[str], list[str]]:
        words = [r.word for r in self.rows]
        origins = [r.origin for r in self.rows]
        attrs = [r.attrs_text for r in self.rows]
        return words, origins, attrs

    def write_into_lists(self, words: list[int], origins: list[str], attrs: list[str]) -> None:
        words[:] = [r.word for r in self.rows]
        origins[:] = [r.origin for r in self.rows]
        attrs[:] = [r.attrs_text for r in self.rows]

    def clone(self) -> "KernelDoc":
        return KernelDoc(
            [r.copy() for r in self.rows],
            labels=self.labels,
            source_meta=self.source_meta,
            next_id=self._next_id,
        )

    def splice(self, start: int, end_exclusive: int, new_rows: Iterable[RowIR]) -> list[RowIR]:
        """Replace ``rows[start:end_exclusive]`` with ``new_rows`` in a single O(N) slice splice."""
        replacement = list(new_rows)
        removed = self.rows[start:end_exclusive]
        self.rows[start:end_exclusive] = replacement
        return removed

    def origin_to_pc(self) -> dict[int, int]:
        """Return ``{origin_pc: current_byte_pc}`` for all surviving original rows."""
        out: dict[int, int] = {}
        for i, r in enumerate(self.rows):
            if r.origin_pc is not None:
                out[r.origin_pc] = i * 16
        return out

    def ensure_decoded(self, decode_fn: Callable[[list[int]], list[str]]) -> list[str]:
        """Decode only rows with ``row.decoded is None``, preserving cached text on unchanged rows."""
        missing_idx = [i for i, r in enumerate(self.rows) if r.decoded is None]
        if missing_idx:
            texts = decode_fn([self.rows[i].word for i in missing_idx])
            if len(texts) != len(missing_idx):
                raise ValueError(f"decoder returned {len(texts)} texts for {len(missing_idx)} words")
            for idx, text in zip(missing_idx, texts):
                self.rows[idx].decoded = text
        return [r.decoded or "" for r in self.rows]

    def words(self) -> list[int]:
        return [r.word for r in self.rows]

    def origins(self) -> list[str]:
        return [r.origin for r in self.rows]

    def attrs(self) -> list[str]:
        return [r.attrs_text for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)
