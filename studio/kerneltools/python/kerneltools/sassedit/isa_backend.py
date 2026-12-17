"""Protocol and default adapter for SASS decode, assembly, and register-R/W backends."""
from __future__ import annotations

from typing import ContextManager, Optional, Protocol, Sequence, runtime_checkable


@runtime_checkable
class IsaBackend(Protocol):
    """Interface wrapping SASS word decoding, assembly, verification, and operand R/W queries."""

    def decode_words(self, words: Sequence[int], sm: Optional[int] = None) -> list[str]:
        """Decode 128-bit instruction words to SASS strings."""
        ...

    def sched_texts(self, words: Sequence[int], sm: Optional[int] = None) -> list[str]:
        """Decode 128-bit words with absolute PC-relative targets and descriptor pairs."""
        ...

    def assemble(self, text: str, *, control: Optional[dict] = None,
                 oracle_verify: Optional[bool] = None) -> int:
        """Assemble one SASS instruction string to a 128-bit integer word."""
        ...

    def batched_oracle_verify(self, *, join: bool = False) -> ContextManager[None]:
        """Batch oracle cross-checks across a loop of assemble calls."""
        ...

    def row_rw(self, text: str, word: Optional[int] = None,
               arch: Optional[str] = None) -> Optional[tuple[set[str], set[str]]]:
        """Return ``(defs, reads)`` register sets for one instruction, or None if unavailable."""
        ...


class DefaultIsaBackend:
    """IsaBackend implementation backed by kerneltools.sassedit's text, asm, and defuse modules."""

    __slots__ = ()

    def decode_words(self, words: Sequence[int], sm: Optional[int] = None) -> list[str]:
        from kerneltools.sassedit import session as _session, text as _text
        wlist = list(words)
        if sm is None:
            return _text._decode_words(wlist)
        with _session.material(int(sm)):
            return _text._decode_words(wlist)

    def sched_texts(self, words: Sequence[int], sm: Optional[int] = None) -> list[str]:
        from kerneltools.sassedit import session as _session, text as _text
        wlist = list(words)
        if sm is None:
            return _text._sched_texts(wlist)
        with _session.material(int(sm)):
            return _text._sched_texts(wlist)

    def assemble(self, text: str, *, control: Optional[dict] = None,
                 oracle_verify: Optional[bool] = None) -> int:
        from kerneltools.sassedit import asm as _asm
        return _asm._assemble_sass_word_quiet(text, control=control, oracle_verify=oracle_verify)

    def batched_oracle_verify(self, *, join: bool = False) -> ContextManager[None]:
        from kerneltools.sassedit import asm as _asm
        return _asm._batched_oracle_verify(join=join)

    def row_rw(self, text: str, word: Optional[int] = None,
               arch: Optional[str] = None) -> Optional[tuple[set[str], set[str]]]:
        from kerneltools.sassedit import defuse as _defuse, edits as _edits
        rw_mod = _defuse._load_sass_rw()
        if rw_mod is None:
            return None
        return _edits._operand_registers(rw_mod, text)


def get_backend() -> IsaBackend:
    """Return the default stateless ISA backend adapter."""
    return DefaultIsaBackend()
