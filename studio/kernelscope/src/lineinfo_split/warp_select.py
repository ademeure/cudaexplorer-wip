"""Which warps a trace captures: the CUDA trace's ``warps`` words.

A selection is a set of blocks crossed with a set of warps in each block, so "warps 0 and 3 of
blocks 0, 17 and 40" is ``{"blocks": [0, 17, 40], "in_block": [0, 3]}``. The same set as text
is ``"blocks=0,17,40 in_block=0,3"``, and :func:`parse` takes either. A block is its linear index (``x + y * grid.x + z * grid.x * grid.y``), a warp is its
index inside the block (thread ``32 * w`` to ``32 * w + 31``), and ``"lo-hi"`` is an inclusive
range of either. ``in_block`` defaults to ``"all"``: every warp of each block.

A persistent kernel's behaviour follows the SM a block landed on, which the driver chooses at
launch, so a set can name SMs in place of blocks: ``{"smids": [0, 1], "in_block": [0]}`` is warp
0 of the blocks that run on SM 0 and SM 1. The run resolves it: each traced block claims a place
on its SM as it first reaches a probe. ``blocks_per_sm`` (default 1) is how many blocks an SM
keeps, the first to arrive; ``one_block_per_sm: true`` states that each SM runs one block, and a
trace that finds a second refuses instead of returning a mix. As text:
``"smids=0,1 in_block=0 one_block_per_sm=true"``.

The device side reads a selection as a table of u32 words (:meth:`WarpSet.table` for blocks,
:meth:`WarpSet.sm_table` for SMs), which ``runtime/lis_probe.cuh`` documents beside the gates.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Optional, Tuple

KEYS = ("blocks", "smids", "in_block", "blocks_per_sm", "one_block_per_sm")
# a block holds at most 1024 threads, so its warps fit one 32-bit mask
MAX_WARPS_IN_BLOCK = 32
# the table holds a word per block of the grid; a larger grid traces by `warp` instead
MAX_GRID_BLOCKS = 1 << 20
# an SM id is the device's own (%smid), below this on every board the tools know
MAX_SMID = 1024
MAX_BLOCKS_PER_SM = 64
EXAMPLE = '{"blocks": [0, 17, 40], "in_block": [0, 3]} (or the text "blocks=0,17,40 in_block=0,3")'
SM_EXAMPLE = ('{"smids": [0, 1], "in_block": [0], "one_block_per_sm": true} (or the text '
              '"smids=0,1 in_block=0 one_block_per_sm=true")')

_RANGE = re.compile(r"^(\d+)-(\d+)$")
_INT = re.compile(r"^\d+$")


class WarpSelectError(ValueError):
    """A ``warps`` selection that cannot be traced, in words that name the fix. ``code`` is
    the refusal's: a malformed set, one that names what the launch has not, or a grid whose
    table would be too big."""

    def __init__(self, message: str, code: str = "bad_warps"):
        super().__init__(message)
        self.code = code


@dataclasses.dataclass(frozen=True)
class WarpSet:
    """Sorted, distinct ``blocks`` or ``smids`` (one of them), and ``in_block``: sorted, distinct
    warp indices or None for every warp of a block. With ``smids``: ``blocks_per_sm`` blocks are
    kept on each SM, and ``one_block_per_sm`` refuses a trace that finds more than one."""
    blocks: Tuple[int, ...] = ()
    in_block: Optional[Tuple[int, ...]] = None
    smids: Tuple[int, ...] = ()
    blocks_per_sm: int = 1
    one_block_per_sm: bool = False

    @property
    def count(self) -> int:
        """How many warps record at most (a checked set): exact for blocks, and for SMs the
        places the trace holds, each SM's ``blocks_per_sm`` blocks."""
        units = len(self.smids) * self.blocks_per_sm if self.smids else len(self.blocks)
        return units * len(self.in_block)

    def checked(self, grid_blocks: int, warps_per_block: int) -> "WarpSet":
        """The selection against a launch, with ``in_block`` resolved -> a WarpSet whose
        ``in_block`` is a tuple; raises when it names a block or a warp the launch has not."""
        outside = [b for b in self.blocks if b >= grid_blocks]
        if outside:
            raise WarpSelectError(
                f"warps.blocks names block {outside[0]}"
                + (f" and {len(outside) - 1} more" if len(outside) > 1 else "")
                + f", but this launch has {grid_blocks} block(s): valid 0..{grid_blocks - 1}",
                "warps_outside_launch")
        in_block = self.in_block
        if in_block is None:
            in_block = tuple(range(warps_per_block))
        elif in_block[-1] >= warps_per_block:
            raise WarpSelectError(
                f"warps.in_block names warp {in_block[-1]}, but a block of this launch has "
                f"{warps_per_block} warp(s): valid 0..{warps_per_block - 1}, or \"all\"",
                "warps_outside_launch")
        if grid_blocks > MAX_GRID_BLOCKS and len(self.blocks) * len(in_block) > 1:
            raise WarpSelectError(
                f"a set of two or more warps takes a grid of at most {MAX_GRID_BLOCKS} blocks "
                f"(this launch has {grid_blocks}): trace one warp (one block and one warp in it)",
                "warps_grid_too_big")
        return dataclasses.replace(self, in_block=in_block)

    def one_warp(self, grid_blocks: int, warps_per_block: int) -> int:
        """The global index of the set's only warp, for a trace that records one; raises when
        the set holds more."""
        if self.smids:
            raise WarpSelectError(
                "a block trace (scope: block) records one warp of one block, named before the "
                "run, and 'warps' names SMs: name the block (warps: {\"blocks\": [B], "
                "\"in_block\": [W]}), or trace the kernel's parts (scope: parts)")
        chosen = self.checked(grid_blocks, warps_per_block)
        picked = chosen.global_warps(warps_per_block)
        if len(picked) > 1:
            raise WarpSelectError(
                f"a block trace (scope: block) records one warp, and 'warps' names "
                f"{len(picked)}: name one block and one warp in it (warps: {{\"blocks\": "
                f"[{chosen.blocks[0]}], \"in_block\": [{chosen.in_block[0]}]}}), or trace "
                "the kernel's parts (scope: parts)")
        return picked[0]

    def global_warps(self, warps_per_block: int) -> list:
        """Each traced warp's global index, in the device's row order (a checked set)."""
        return [b * warps_per_block + w for b in self.blocks for w in self.in_block]

    def table(self, grid_blocks: int) -> bytes:
        """The device's table (a checked set), little-endian u32 words: the in-block warp
        mask, the grid's block count, then per block its 1-based rank among the traced blocks,
        0 when it is not traced."""
        mask = 0
        for w in self.in_block:
            mask |= 1 << w
        words = [mask, grid_blocks] + [0] * grid_blocks
        for rank, b in enumerate(self.blocks):
            words[2 + b] = rank + 1
        return b"".join(int(w).to_bytes(4, "little") for w in words)

    def _mask(self) -> int:
        mask = 0
        for w in self.in_block:
            mask |= 1 << w
        return mask

    def sm_table(self) -> bytes:
        """The device's table of a set by SM (a checked set), little-endian u32 words, which
        the run writes and the host reads back (:meth:`sm_result`): the in-block warp mask, the
        entries (the highest chosen smid + 1), ``blocks_per_sm``, a spare word, then per smid
        its 1-based rank among the chosen SMs (0: not chosen), then per chosen SM
        ``blocks_per_sm`` owner words and one witness word, all zero."""
        entries = self.smids[-1] + 1
        ranks = [0] * entries
        for rank, smid in enumerate(self.smids):
            ranks[smid] = rank + 1
        words = ([self._mask(), entries, self.blocks_per_sm, 0] + ranks
                 + [0] * (len(self.smids) * (self.blocks_per_sm + 1)))
        return b"".join(int(w).to_bytes(4, "little") for w in words)

    def sm_result(self, raw: bytes) -> list:
        """What the run left in :meth:`sm_table` -> per chosen SM ``{"smid", "blocks", "more"}``:
        the blocks that took its places, in the order they arrived (linear block ids), and
        ``more``, the first block that found no place left, or None."""
        words = [int.from_bytes(raw[i:i + 4], "little") for i in range(0, len(raw) - 3, 4)]
        base, n = 4 + self.smids[-1] + 1, self.blocks_per_sm
        need = base + len(self.smids) * (n + 1)
        if len(words) < need:
            raise WarpSelectError(f"the table of SMs read back {len(words)} words, not the "
                                  f"{need} the trace sent", "warps_table_unread")
        out = []
        for rank, smid in enumerate(self.smids):
            own = words[base + rank * (n + 1):base + (rank + 1) * (n + 1)]
            out.append({"smid": smid, "blocks": [w - 1 for w in own[:n] if w],
                        "more": own[n] - 1 if own[n] else None})
        return out

    def describe(self) -> dict:
        """What a trace document records of the selection (a checked set)."""
        if self.smids:
            return {"smids": list(self.smids), "in_block": list(self.in_block),
                    **({"one_block_per_sm": True} if self.one_block_per_sm
                       else {"blocks_per_sm": self.blocks_per_sm}),
                    "count": self.count}
        return {"blocks": list(self.blocks), "in_block": list(self.in_block), "count": self.count}


def _text_fields(text: str) -> dict:
    out = {}
    for token in text.split():
        key, eq, value = token.partition("=")
        if not eq or not value or key in out:
            raise WarpSelectError(
                f"'warps' as text is key=value fields separated by spaces, each key once "
                f"(got {token!r}): {EXAMPLE}")
        out[key] = ("all" if value == "all"
                    else value if key in ("blocks_per_sm", "one_block_per_sm") else value.split(","))
    return out


def _indices(v, where: str, what: str) -> Tuple[int, ...]:
    """A list of non-negative ints and ``"lo-hi"`` ranges -> sorted, distinct ints."""
    if isinstance(v, (int, str)) and not isinstance(v, bool):
        v = [v]
    if not isinstance(v, (list, tuple)) or not v:
        raise WarpSelectError(f"{where} must be a non-empty list of {what} indices, each an "
                              f"int or an inclusive range \"lo-hi\" (got {v!r})")
    out = set()
    for item in v:
        if isinstance(item, str) and _INT.match(item):
            item = int(item)
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            out.add(item)
            continue
        m = _RANGE.match(item) if isinstance(item, str) else None
        if m is None or int(m.group(1)) > int(m.group(2)):
            raise WarpSelectError(f"{where} holds {item!r}: each entry is a {what} index "
                                  "(an int >= 0) or an inclusive range \"lo-hi\" with lo <= hi")
        if int(m.group(2)) - int(m.group(1)) >= MAX_GRID_BLOCKS:
            raise WarpSelectError(f"{where} range {item!r} is past {MAX_GRID_BLOCKS} entries")
        out.update(range(int(m.group(1)), int(m.group(2)) + 1))
    return tuple(sorted(out))


def parse(warps) -> Optional[WarpSet]:
    """A request's ``warps`` (an object or its text form) -> a :class:`WarpSet`, or None when
    absent. The launch is checked later, by :meth:`WarpSet.checked`."""
    if warps is None:
        return None
    if isinstance(warps, str):
        warps = _text_fields(warps)
    if not isinstance(warps, dict):
        raise WarpSelectError(f"'warps' must be an object or its text form: {EXAMPLE}")
    unknown = sorted(set(warps) - set(KEYS))
    if unknown:
        raise WarpSelectError(f"'warps' has unknown key(s) {unknown}; it takes "
                              f"{', '.join(KEYS)}: {EXAMPLE}")
    by_block, by_sm = warps.get("blocks") is not None, warps.get("smids") is not None
    if by_block == by_sm:
        raise WarpSelectError(
            "'warps' needs blocks or smids, one of them: the blocks whose warps are traced "
            f"({EXAMPLE}), or the SMs whose blocks are ({SM_EXAMPLE})")
    in_block = warps.get("in_block")
    if in_block is not None and in_block != "all":
        in_block = _indices(in_block, "warps.in_block", "warp")
        if in_block[-1] >= MAX_WARPS_IN_BLOCK:
            raise WarpSelectError(f"warps.in_block names warp {in_block[-1]}: a block holds at "
                                  f"most {MAX_WARPS_IN_BLOCK} warps (0..{MAX_WARPS_IN_BLOCK - 1})")
    else:
        in_block = None
    per_sm, one = warps.get("blocks_per_sm"), warps.get("one_block_per_sm")
    if by_block:
        if per_sm is not None or one is not None:
            raise WarpSelectError("warps.blocks_per_sm and warps.one_block_per_sm go with smids, "
                                  f"not with blocks: {SM_EXAMPLE}")
        return WarpSet(_indices(warps["blocks"], "warps.blocks", "block"), in_block)
    smids = _indices(warps["smids"], "warps.smids", "SM")
    if smids[-1] >= MAX_SMID:
        raise WarpSelectError(f"warps.smids names SM {smids[-1]}: an SM id is below {MAX_SMID}")
    if isinstance(one, str):
        one = {"true": True, "false": False}.get(one.lower(), one)
    if one is not None and not isinstance(one, bool):
        raise WarpSelectError("warps.one_block_per_sm must be true or false: true states that each "
                              "SM runs one block, and a trace that finds a second refuses")
    if isinstance(per_sm, str) and _INT.match(per_sm):
        per_sm = int(per_sm)
    if per_sm is not None and (isinstance(per_sm, bool) or not isinstance(per_sm, int)
                               or not 1 <= per_sm <= MAX_BLOCKS_PER_SM):
        raise WarpSelectError(f"warps.blocks_per_sm must be an int 1..{MAX_BLOCKS_PER_SM}: how "
                              "many blocks each SM keeps, the first to reach a probe")
    if one and per_sm not in (None, 1):
        raise WarpSelectError("warps.one_block_per_sm states one block an SM, so it cannot go "
                              f"with blocks_per_sm {per_sm}: give one of them")
    return WarpSet((), in_block, smids, per_sm or 1, bool(one))
