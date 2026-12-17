"""The rows SASS Trace adds (docs/SASS_TRACE.md), as a ``qrc-sass-recipe-v1`` recipe kernelbox's edit lane
assembles and the scheduler of record fills: a pinned prologue before row 0, the original body
byte-identical, and a scheduled copy after the last row.

The prologue runs in every warp: it finds the warp's global index, reads the host-written header and
``BRA.U``s to the original row 0 when untraced; a traced warp finds its ring, writes its status record,
drains every scoreboard and branches to the copy. Every prologue row is pinned at ktime's measured setup
floors: a scheduled row in front of the user's first rows makes the scheduler re-derive their waits, and a
gained wait on a user row fails the identity gate. Its scratch is not live into row 0.

The copy carries every reachable row with ``.reuse`` dropped (sound only beside the neighbours ptxas chose)
and branches retargeted inside the copy. Local subroutines are copied with the function and their return
pcs re-baked; a system call's LEPC is relabelled so the routine returns into the copy. A jump table's BRX is
replaced by compares against each case's entry. Before a writing row a vote takes the executed-lane mask
under the row's own guard (before, since a row may write its own guard): ``VOTE.ANY`` into the quad in the
vector profile, ``VOTEU.ANY`` into a uniform register in the others. After it, one record per written unit.

No memory row reads a uniform register: on B300 a vector store read a uniform address stale seven cycles
after the uniform ALU wrote it, while the scheduler's uniform-to-vector floor is six. The ring is a
power of two aligned to its size, so the slot address never carries into the high word.

The dead profile writes the ustgr slot with plain ``STG.E`` through registers dead at each record's place
(sites.py): the lane's address in a dead pair, the value straight from its register (a P or UR value
through the third), then the meta words through the third at the slot base. A place that spills live
registers (as ktime's spill does) saves each by ``STL [R1-S+4k]`` in front of its first record row and restores it by
``LDL`` behind its last record's rows, its fence included: free rows like the rest, whose waits the
scheduler of record sets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..ktime import dualcopy as _dc
from ..ktime import epilogue as _epi
from ..ktime import regplan as _kregplan
from ..ktime import spell as _spell
from ..ktime.emit import R2UR_STALL
from ..ktime.model import KtimeError, ULDC_FIXED_STALL, fixed_latency, scoreboarded, ur_move_to_ualu_stall
from ..regsite import spill as _spill
from . import tensormap as _tensormap
from .model import (FENCE_NONE, FENCE_ROWS, HEADER_ENTRY_BYTES, SM_ENTRIES, SM_ENTRY0, SM_WARP_ENTRY0,
                    SM_WHO_ENTRY0, KEEP_FIRST, KIND_AR, KIND_MAP, KIND_P, KIND_R, KIND_UR, LANE_BYTES,
                    META_OFF_USTGR, PROFILE_DEAD, PROFILE_VECTOR, READ_CLASS, STATUS_MAGIC, Guard, Kit, Layout,
                    Row, SasstraceError, Slot, form_terms)
from .sites import DeadSite, place_of
from .slots import JumpTable, guard_of, root_of

__all__ = ["Program", "build_program", "recipe_ops", "ORIG_LABEL", "WG_WAIT_STALL_FLOOR",
           "COPY_LABEL", "strip_reuse", "USTGR"]

# the original row 0, which verify.check_identity resolves by base row
ORIG_LABEL = "sasstrace_orig"
COPY_LABEL = "st_r0"
# the 32-bit uniform store ktime's exit block proved on silicon; kernelbox refuses the 64-bit form's pair
# read as ruleless
USTGR = "USTGR.E.NA.STRONG.GPU"
# a uniform ALU write reaches a USTGR's late read after 8 cycles (sm_100a: stale at 7)
USTGR_FRESH = 8
# the least stall after the MOV of a map record load's address high half (_map_rows): at exact's 4 an H100
# read it stale and faulted; at 8 the exact audit finds no window of the record below nvidia_mimicry's floor
MAP_ADDR_STALL = 8

# the copy and the recipe are ktime.dualcopy's, shared with ktime's dual-copy capture
WG_WAIT_STALL_FLOOR = _dc.WG_WAIT_STALL_FLOOR


strip_reuse = _dc.strip_reuse
_disp = _dc.disp


def _fail(kind: str, message: str) -> SasstraceError:
    return SasstraceError(f"sasstrace_{kind}", message)


def _row_words(i: int) -> str:
    return f"row {i}"


@dataclass
class Program:
    """The rows the build inserts, in program order per region."""
    prologue: List[Row]
    copy: List[Row]
    copy_origin: List[Optional[int]]  # copy index -> original row, None for a row of ours
    copy_first: Dict[int, int]  # original row -> its first copy row (the vote when it has one)
    copy_user: Dict[int, int]  # original row -> the copy index of the row itself
    copy_labels: Dict[str, int]
    orig_branch: int  # prologue index of the BRA.U to the original row 0
    copy_branch: int  # prologue index of the BRA to the copy
    slots: List[Slot] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    # copy index of a return-pc baking row -> (compiler's immediate, the copy's, copy index of its CALL)
    rebaked: Dict[int, Tuple[int, int, int]] = field(default_factory=dict)
    ret_bases: Dict[int, int] = field(default_factory=dict)  # copy index of a RET.REL -> its base
    # ktime's dual copy: the input origin each copy row copies, None for a row of ours
    copy_origins: Optional[List[Optional[str]]] = None
    # the same map for the return-address proof alone (recipe insert return_proof_origins), when the
    # copy holds a copied CALL: it frees the copy's own reconvergence rows, and the fill waiver never reads it
    return_proof_origins: Optional[List[Optional[str]]] = None
    # the dead profile: per place, the copy indices of its first and last record row and its scratch
    dead_spans: Dict[Tuple[int, str], Tuple[int, int, Tuple[int, ...]]] = field(default_factory=dict)
    # a spilling place's victims: (register, frame slot, copy index of its STL, copy index of its LDL) each,
    # and S, the bytes the frame grows by (regsite.spill.frame_bytes)
    spills: Dict[Tuple[int, str], Tuple[Tuple[int, int, int, int], ...]] = field(default_factory=dict)
    spill_bytes: int = 0

    @property
    def n_prologue(self) -> int:
        return len(self.prologue)

    def ledger(self, n_orig: int) -> Tuple[List[str], Dict[str, int], Dict[str, int]]:
        """``(inserted_texts, inserted_labels, base_labels)`` for ``ktime.verify.check_identity``, in
        final program order (prologue, then the copy after the ``n_orig`` original rows)."""
        texts = [r.declared for r in self.prologue] + [r.declared for r in self.copy]
        labels = {k: self.n_prologue + v for k, v in self.copy_labels.items()}
        return texts, labels, {ORIG_LABEL: 0}


def _pin(stall: int, *, yld: Optional[int] = None, wr: int = 7, rd: int = 7,
         wait: int = 0) -> dict:
    return _epi.pinned_ctrl(stall, yld=yld, wr=wr, rd=rd, wait=wait)


PROLOGUE_SCRATCH = (0, 4, 0)
# ISETP -> @P BRA: the scheduler of record's answer on sm_75/80/89 (conservative tables)
ISETP_TO_BRA_STALL = 13
# The prologue's default pinned stall. Its rows feed STG/LDG addresses, ISETPs and a BRA.U's predicate,
# not only other uniform ALU rows, so it keeps 8 although ktime's setup stall (epilogue.SETUP_ALU_STALL,
# uniform ALU to uniform ALU only) is 4.
PROLOGUE_STALL = 8


def _prologue_addr_pair(kit: Kit, scratch: Tuple[int, int, int]) -> int:
    """The even R pair the sm_8x prologue forms its global addresses in: a kit pair the copy sets only
    later, clear of the scratch quad and single. The kit's ``r_addr`` may sit in the scratch quad (both may
    use the two registers above the kernel's ceiling), and the quad still holds the status record when its
    address is formed. When setup needs the kit's quad too, the planner reserves r_addr."""
    q, a, _up = scratch
    taken = set(range(q, q + 4)) | {a}
    for base in (kit.r_addr, kit.r_quad, None if kit.r_quad is None else kit.r_quad + 2):
        if base is not None and base % 2 == 0 and not {base, base + 1} & taken:
            return base
    raise SasstraceError(
        "sasstrace_form",
        f"no kit register pair is clear of the prologue's scratch {scratch!r} "
        f"for its descriptor-form address (kit {kit.record()}; emitter bug)")


def prologue_rows(kit: Kit, layout: Layout, *, arch: str, grid, block,
                  param_slot: int, scratch: Tuple[int, int, int] = PROLOGUE_SCRATCH, amap=None
                  ) -> Tuple[List[Row], int, int]:
    """-> ``(rows, index of the BRA.U to the original, index of the BRA to the copy)``. Scratch: the quad
    ``R{q}..R{q+3}``, ``R{a}`` and ``UP{up}`` (``P{up}`` where a branch reads no uniform predicate). An
    address map's prologue (``amap``, with ``layout.addrmap_bytes``) ends at its own tail."""
    q, a, up = scratch
    if q % 4 or a in range(q, q + 4) or not 0 <= up <= 6:
        raise ValueError(f"bad prologue scratch {scratch!r}")
    sb = kit.sb
    move = ur_move_to_ualu_stall(arch)
    A0, A1 = kit.ur_addr, kit.ur_addr + 1
    B0, B1 = kit.ur_meta, kit.ur_meta + 1          # the buffer pointer for now
    T, L, N = kit.ur_t, kit.ur_base_lo, kit.ur_n
    gx, gy, gz, bx, by, bz, wpb = _epi.launch_dims(grid, block)
    src = _epi.src_ctrl(sb)

    def use(stall: int = PROLOGUE_STALL) -> dict:
        return _epi.use_ctrl(sb, stall)

    def alu(stall: int = PROLOGUE_STALL) -> dict:
        return _epi.alu_ctrl(stall)

    # a scoreboarded R2UR (sm_75/80/89) arms sb and its reader waits; a fixed-latency ULDC holds by stall
    r2ur_sb = scoreboarded("R2UR", arch)

    def r2ur() -> dict:
        if r2ur_sb:
            return _pin(R2UR_STALL, yld=0, wr=sb, wait=1 << sb)
        return use(move)

    def after_r2ur() -> dict:
        return use() if r2ur_sb else alu()

    def put_r2ur(text: str) -> None:
        # A scoreboarded R2UR may read its source after the next S2R overwrites it
        rows.append(Row(text, r2ur()))
        if r2ur_sb:
            rows.append(Row("NOP", _pin(1, yld=0, wait=1 << sb)))

    def const_load() -> dict:
        root = root_of(_spell.lower("LDCU.64 UR0, c[0x0][0x0]", arch))
        return alu(ULDC_FIXED_STALL) if fixed_latency(root, arch) else src

    rows: List[Row] = []
    for kind, text in _epi.linear_tid_ops(a, T, L, (bx, by, bz)):
        if kind == "s2r":
            rows.append(Row(text, src))
        elif kind == "r2ur":
            put_r2ur(text)
        else:
            rows.append(Row(text, after_r2ur()))
    sm = layout.sm_table
    if sm:
        # A set of warps by SM (model.Layout.sm_header). UR{T} is the warp's index in its block:
        # its entry gives its rank among the traced warps, the SM's entry the SM's first ring, and
        # their sum is the warp's ring, or past every count when either is not traced.
        if kit.ur_desc is not None:
            raise SasstraceError(
                "sasstrace_arch",
                f"a set of warps by SM (warps {{smids}}) is built for the arches whose global ops "
                f"take a plain address, and {arch} reads a hidden descriptor: trace the blocks by "
                "name (warps {blocks, in_block}); a CUDA trace of the same SMs lists them in warps.sms")
        entry = hex(HEADER_ENTRY_BYTES)
        load = _pin(_epi.SETUP_SRC_STALL, yld=0, wr=sb, wait=1 << sb)
        rows.append(Row(f"LDCU.64 UR{B0}, c[0x0][{hex(param_slot)}]", const_load()))
        rows.append(Row(f"MOV R{a}, {hex(layout.header_off)}", alu()))
        rows.append(Row(f"UIADD3 UR{L}, UPT, UPT, UR{T}, {hex(SM_WARP_ENTRY0)}, URZ", alu()))
        rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{L}, {entry}, UR{B0}", use()))
        rows.append(Row(f"LDG.E R{q + 3}, [R{a}.U32+UR{A0}]", load))
        put_r2ur(f"R2UR UR{N}, R{q + 3}")                      # the warp's rank in its block
        rows.append(Row(f"S2R R{q}, SR_VIRTUALSMID", src))
        put_r2ur(f"R2UR UR{L}, R{q}")
        # an SM id is masked to the table; no board the tools know reaches SM_ENTRIES
        rows.append(Row(f"ULOP3.LUT UR{L}, UR{L}, {hex(SM_ENTRIES - 1)}, URZ, 0xc0, !UPT", after_r2ur()))
        rows.append(Row(f"UIADD3 UR{L}, UPT, UPT, UR{L}, {hex(SM_ENTRY0)}, URZ", alu()))
        rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{L}, {entry}, UR{B0}", alu()))
        rows.append(Row(f"LDG.E R{q + 2}, [R{a}.U32+UR{A0}]", load))
        put_r2ur(f"R2UR UR{L}, R{q + 2}")                      # the SM's first ring
        rows.append(Row(f"UIADD3 UR{N}, UPT, UPT, UR{N}, UR{L}, URZ", after_r2ur()))
        rows.append(Row(f"IADD3 R{q}, PT, PT, R{q}, 0x1, RZ", alu()))  # the SM id + 1, for the warp's own entry
    rows.append(Row(f"S2UR UR{L}, SR_CTAID.X", src))
    rows.append(Row(f"UIMAD UR{T}, UR{L}, {hex(wpb)}, UR{T}", use()))
    if gy > 1 or gz > 1:
        rows.append(Row(f"S2UR UR{L}, SR_CTAID.Y", src))
        rows.append(Row(f"UIMAD UR{T}, UR{L}, {hex(gx * wpb)}, UR{T}", use()))
        if gz > 1:
            rows.append(Row(f"S2UR UR{L}, SR_CTAID.Z", src))
            rows.append(Row(f"UIMAD UR{T}, UR{L}, {hex(gx * gy * wpb)}, UR{T}", use()))
    if sm:
        # every warp of the grid says which SM it ran on, in its own entry (model.Layout.sm_resolved)
        rows.append(Row(f"UIADD3 UR{L}, UPT, UPT, UR{T}, {hex(SM_WHO_ENTRY0)}, URZ", alu()))
        rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{L}, {hex(HEADER_ENTRY_BYTES)}, UR{B0}", alu()))
        rows.append(Row(f"STG.E [R{a}.U32+UR{A0}], R{q}", _pin(2, yld=0, rd=sb)))
        rows.append(Row("NOP", _pin(1, yld=0, wait=0x3f)))
        rows.append(Row(f"UMOV UR{T}, UR{N}", alu()))            # the ring index
    else:
        rows.append(Row(f"LDCU.64 UR{B0}, c[0x0][{hex(param_slot)}]", const_load()))
    D = kit.ur_desc
    if D is not None:
        # sm_80/sm_89: every global op reads a descriptor pair its text does not print, so ours
        # name the kit's, loaded here from the kernel's own offset. [R.U32+URb] would read the address pair
        # as the descriptor, so the address goes to a kit R pair clear of the scratch; sm_8x's LDG desc
        # form takes no immediate
        if kit.mem_desc is None:
            raise SasstraceError(
                "sasstrace_arch", "the kit owns a descriptor pair but no descriptor offset (driver bug)")
        rows.append(Row(f"LDCU.64 UR{D}, c[0x0][{hex(kit.mem_desc)}]", const_load()))
        ra = _prologue_addr_pair(kit, scratch)
        rows.append(Row(f"UMOV UR{L}, 0x1", alu()))
        rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{L}, {hex(layout.header_off)}, UR{B0}", alu()))
        if layout.table_warps:
            # a set of warps: the warp's own header entry (Layout.header)
            rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{T}, {hex(HEADER_ENTRY_BYTES)}, UR{A0}", alu()))
        rows.append(Row(f"MOV R{ra}, UR{A0}", alu()))
        rows.append(Row(f"MOV R{ra + 1}, UR{A1}", alu()))
        rows.append(Row(f"LDG.E.128 R{q}, desc[UR{D}][R{ra}.64]",
                        _pin(_epi.SETUP_SRC_STALL, yld=0, wr=sb, wait=1 << sb)))
    else:
        # R{a} stays the guard offset through the status store below
        if not sm:
            rows.append(Row(f"MOV R{a}, {hex(layout.header_off)}", alu()))
        hdr = B0
        if layout.table_warps and not sm:
            # a set of warps: the warp's own header entry (Layout.header), through the address
            # pair, which nothing holds before the branch
            # it reads the buffer pointer the constant load just wrote, so it waits as a reader does
            rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{T}, {hex(HEADER_ENTRY_BYTES)}, UR{B0}", use()))
            hdr = A0
        rows.append(Row(f"LDG.E.128 R{q}, [R{a}.U32+UR{hdr}]",
                        _pin(_epi.SETUP_SRC_STALL, yld=0, wr=sb, wait=1 << sb)))
    if sm:
        put_r2ur(f"R2UR UR{N}, R{q + 2}")                   # count; UR{T} is the ring index already
    else:
        put_r2ur(f"R2UR UR{L}, R{q + 1}")                   # first warp
        put_r2ur(f"R2UR UR{N}, R{q + 2}")                   # count
        rows.append(Row(f"UIADD3 UR{T}, UPT, UPT, UR{T}, -UR{L}, URZ", after_r2ur()))  # idx
    if _spell.has_uniform_branch(arch):
        rows.append(Row(f"UISETP.GE.U32.AND UP{up}, UPT, UR{T}, UR{N}, UPT", alu()))
        branch = f"BRA.U UP{up},"
    else:
        # sm_75/80 branch on a vector predicate only; R{q+3}, the header's unread last word, carries idx
        rows.append(Row(f"MOV R{q + 3}, UR{T}", alu()))
        rows.append(Row(f"ISETP.GE.U32.AND P{up}, PT, R{q + 3}, UR{N}, PT", alu(ISETP_TO_BRA_STALL)))
        branch = f"@P{up} BRA"
    # the drain: both paths start empty, and the BRA.U issues >= 2 cycles after its UP producer
    rows.append(Row("NOP", _pin(2, yld=0, wait=0x3f)))
    orig_branch = len(rows)
    rows.append(Row(f"{branch} __ORIG__", _pin(2, yld=0), ledger=f"{branch} `({ORIG_LABEL})"))
    if layout.addrmap_bytes:
        rows += _addrmap_prologue_tail(kit, layout, amap, arch, scratch, alu, const_load)
        copy_branch = len(rows)
        rows.append(Row("BRA __COPY__", _pin(1, yld=0), ledger=f"BRA `({COPY_LABEL})"))
        return rows, orig_branch, copy_branch
    ring = layout.ring_bytes
    rows.append(Row(f"UMOV UR{A0}, UR{B0}", alu()))
    rows.append(Row(f"UMOV UR{A1}, UR{B1}", alu()))
    rows.append(Row(f"MOV R{q + 1}, UR{B0}", alu()))            # buf_lo
    rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{N}, 0x10, UR{A0}", alu()))
    rows.append(Row(f"UMOV UR{L}, 0x1", alu()))
    rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{L}, "
                    f"{hex(layout.status_off + ring - 1)}, UR{A0}", alu()))
    rows.append(Row(f"ULOP3.LUT UR{A0}, UR{A0}, {hex((~(ring - 1)) & 0xffffffff)}, "
                    f"URZ, 0xc0, !UPT", alu()))                # ring 0
    rows.append(Row(f"UIMAD.WIDE.U32 UR{A0}, UR{T}, {hex(ring)}, UR{A0}", alu()))
    rows.append(Row(f"UMOV UR{L}, UR{A0}", alu()))              # base_lo
    # the status record {ring_lo, buf_lo, idx, magic}
    rows.append(Row(f"MOV R{q}, UR{A0}", alu()))
    rows.append(Row(f"MOV R{q + 2}, UR{T}", alu()))
    rows.append(Row(f"MOV R{q + 3}, {hex(STATUS_MAGIC)}", alu()))
    rows.append(Row(f"UMOV UR{N}, 0x1", alu()))
    rows.append(Row(f"UIMAD.WIDE.U32 UR{B0}, UR{T}, 0x10, UR{B0}", alu()))
    rows.append(Row(f"UIMAD.WIDE.U32 UR{B0}, UR{N}, "
                    f"{hex(layout.status_off - layout.header_off)}, UR{B0}", alu()))
    if D is not None:
        # the status record's address in the kit pair; the guard R{a} carries elsewhere is the immediate
        rows.append(Row(f"MOV R{ra}, UR{B0}", alu()))
        rows.append(Row(f"MOV R{ra + 1}, UR{B1}", alu()))
        rows.append(Row(f"STG.E.128 desc[UR{D}][R{ra}.64+{hex(layout.header_off)}], R{q}",
                        _pin(2, yld=0, rd=sb)))
    else:
        rows.append(Row(f"STG.E.128 [R{a}.U32+UR{B0}], R{q}", _pin(2, yld=0, rd=sb)))
    # the store may read its sources late: drain before the copy's state reuses them
    rows.append(Row("NOP", _pin(1, yld=0, wait=0x3f)))
    # counter zero, the lane offset (x16 vector, x4 USTGR), the address pair's high word; the dead
    # profile forms the last two at each record, in registers dead there
    rows.append(Row(f"UMOV UR{kit.ur_cnt}, URZ", alu()))
    if kit.profile != PROFILE_DEAD:
        rows.append(Row(f"S2R R{a}, SR_LANEID", src))
        shift = 0x4 if kit.profile == PROFILE_VECTOR else 0x2
        rows.append(Row(f"SHF.L.U32 R{kit.r_lane}, R{a}, {hex(shift)}, RZ", use(move)))
        rows.append(Row(f"MOV R{kit.r_addr + 1}, UR{A1}", alu()))
        if kit.held:
            # the held kit keeps its ring base in R: the lane register takes base_lo, since the copy
            # holds no UR but the count (each record forms its slot's address from the two)
            rows.append(Row(f"IADD3 R{kit.r_lane}, PT, PT, R{kit.r_lane}, UR{L}, RZ", alu()))
    rows.append(Row("NOP", _pin(1, yld=0, wait=0x3f)))
    copy_branch = len(rows)
    rows.append(Row("BRA __COPY__", _pin(1, yld=0), ledger=f"BRA `({COPY_LABEL})"))
    return rows, orig_branch, copy_branch


def _addrmap_prologue_tail(kit: Kit, layout: Layout, amap, arch: str, scratch: Tuple[int, int, int], alu,
                           const_load) -> List[Row]:
    """An address map's prologue after the warp test (docs/SASS_TRACE.md §3e): the warp's status record
    {0, buf_lo, idx, STATUS_MAGIC}, which says it entered the copy; each buffer's pointer, as the kernel reads
    it, in the region's table (every warp writes the same bytes), so the host can place a TMA copy's global
    bytes; the address pair keeps the buffer's base, which every probe offsets; and the kernel's memory
    descriptor goes to the meta pair, which the probes' loads and reductions name. No ring, no counter."""
    q, a, _up = scratch
    sb = kit.sb
    A0, A1 = kit.ur_addr, kit.ur_addr + 1
    B0, B1 = kit.ur_meta, kit.ur_meta + 1
    T, N = kit.ur_t, kit.ur_n
    if kit.mem_desc is None:
        raise SasstraceError("sasstrace_form", "an address map's probes name the kernel's memory descriptor, "
                                               "and the kit holds no descriptor offset (plan bug)")
    rows = [Row(f"UMOV UR{A0}, UR{B0}", alu()), Row(f"UMOV UR{A1}, UR{B1}", alu()),
            Row(f"MOV R{q}, RZ", alu()),                          # no ring
            Row(f"MOV R{q + 1}, UR{B0}", alu()),                  # buf_lo
            Row(f"MOV R{q + 2}, UR{T}", alu()),
            Row(f"MOV R{q + 3}, {hex(STATUS_MAGIC)}", alu()),
            Row(f"UMOV UR{N}, 0x1", alu()),
            Row(f"UIMAD.WIDE.U32 UR{B0}, UR{T}, 0x10, UR{B0}", alu()),
            Row(f"UIMAD.WIDE.U32 UR{B0}, UR{N}, {hex(layout.status_off - layout.header_off)}, UR{B0}", alu()),
            Row(f"STG.E.128 [R{a}.U32+UR{B0}], R{q}", _pin(2, yld=0, rd=sb)),
            Row("NOP", _pin(1, yld=0, wait=0x3f))]
    table = layout.addrmap_off + amap.offsets()["bases"] - layout.header_off      # R{a} holds header_off
    for i, b in enumerate(amap.buffers):
        rows += [Row(f"UMOV UR{N}, 0x1", alu()),
                 Row(f"UIMAD.WIDE.U32 UR{B0}, UR{N}, {hex(table + 8 * i)}, UR{A0}", alu()),
                 Row(_spell.lower(f"LDCU UR{T}, c[0x0][{hex(b.cbank)}]", arch), const_load()),
                 Row(_spell.lower(f"LDCU UR{N}, c[0x0][{hex(b.cbank + 4)}]", arch), const_load()),
                 Row("NOP", _pin(1, yld=0, wait=0x3f)),
                 Row(f"MOV R{q}, UR{T}", alu()), Row(f"MOV R{q + 1}, UR{N}", alu()),
                 Row(f"STG.E.64 [R{a}.U32+UR{B0}], R{q}", _pin(2, yld=0, rd=sb)),
                 Row("NOP", _pin(1, yld=0, wait=0x3f))]
    rows += [Row(_spell.lower(f"LDCU.64 UR{B0}, c[0x0][{hex(kit.mem_desc)}]", arch), const_load()),
             Row("NOP", _pin(1, yld=0, wait=0x3f))]
    return rows


# The address map's probe (docs/SASS_TRACE.md §3e), before each memory row it follows. Its registers: the
# address in the kit's pair, the quad for each buffer's offset, mask and bitmap word, and the lane register
# for the predicates it borrows (P2R before, R2P after). Its uniform registers: the address pair holds the
# trace buffer's base, the meta pair the kernel's memory descriptor, and ur_t / ur_n each buffer's base.
_PROBE_SCRATCH_PS = 4


def _plop_lut(fn) -> int:
    """PLOP3's table for ``fn(a, b, c)``: bit ``4a + 2b + c``."""
    return sum(1 << (4 * a + 2 * b + c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if fn(a, b, c))


def _probe_rows(kit: Kit, amap, layout: Layout, probe, arch: str) -> List[Row]:
    """One probe's rows: form the address each lane names, set its bytes' bits in the buffer it falls in
    (test-then-set), or list it when it falls in none. Every row is guarded by the row's own guard (with an
    LDGSTS source's predicate and an LDSM's address lanes folded in), through a borrowed predicate."""
    from .addrmap import list_info
    if probe.form.get("tma"):
        return _tma_probe_rows(kit, amap, layout, probe)
    form, guard = probe.form, probe.guard
    q, (ra, rb), rsv = kit.r_quad, (kit.r_addr, kit.r_addr + 1), kit.r_lane
    q0, q1, q2, q3 = q, q + 1, q + 2, q + 3
    A0, A1, D, T, N = kit.ur_addr, kit.ur_addr + 1, kit.ur_meta, kit.ur_t, kit.ur_n
    taken = {guard.index} if guard.kind == "P" else set()
    pred = form.get("pred")
    if pred:
        taken.add(int(pred["reg"][1:]))
    free = [p for p in range(7) if p not in taken][:_PROBE_SCRATCH_PS]
    pg, pc, ps, pany = (f"P{p}" for p in free)
    mask = sum(1 << p for p in free)
    rows: List[Row] = [Row(f"P2R R{rsv}, PR, RZ, {hex(mask)}")]
    # the lanes the probe follows, as one predicate operand: (negated, name)
    g: Tuple[bool, str] = (False, "PT")
    if guard.kind == "P":
        g = (guard.negated, f"P{guard.index}")
    elif guard.kind == "UP":
        lut = _plop_lut(lambda a, b, c: c != guard.negated)
        rows.append(Row(f"PLOP3.LUT {pg}, PT, PT, PT, UP{guard.index}, {hex(lut)}, 0x0"))
        g = (False, pg)
    if pred:
        gn, gp = g
        lut = _plop_lut(lambda a, b, c, gn=gn: (a != gn) and (b != bool(pred["neg"])))
        rows.append(Row(f"PLOP3.LUT {pg}, PT, {gp}, {pred['reg']}, PT, {hex(lut)}, 0x0"))
        g = (False, pg)
    lanes = int(form.get("lanes") or 32)
    if lanes < 32:
        rows += [Row(f"S2R R{q3}, SR_LANEID"),
                 Row(f"ISETP.LT.U32.AND {pg}, PT, R{q3}, {hex(lanes)}, {'!' if g[0] else ''}{g[1]}")]
        g = (False, pg)
    gtext = f"{'!' if g[0] else ''}{g[1]}"
    wide = bool(form.get("wide"))
    rows += _address_rows(form, ra, rb, q3, pc, wide)
    offs = amap.offsets()
    base_word = layout.addrmap_off // 4
    nbytes, access = probe.bytes, probe.access
    if wide:
        rows.append(Row(f"ISETP.NE.AND {pany}, PT, RZ, RZ, PT"))           # in no buffer yet
        for b, (r_off, w_off, words) in zip(amap.buffers, offs["buffers"]):
            rows += [Row(_spell.lower(f"LDCU UR{T}, c[0x0][{hex(b.cbank)}]", arch)),
                     Row(_spell.lower(f"LDCU UR{N}, c[0x0][{hex(b.cbank + 4)}]", arch)),
                     Row(f"MOV R{q1}, UR{T}"), Row(f"MOV R{q2}, UR{N}"),
                     Row(f"ISETP.LT.U32.AND {pc}, PT, R{ra}, R{q1}, PT"),            # the low word borrows
                     Row(f"IADD3 R{q0}, PT, PT, R{ra}, -R{q1}, RZ"),
                     Row(f"IADD3 R{q2}, PT, PT, R{rb}, -R{q2}, RZ"),
                     Row(f"@{pc} IADD3 R{q2}, PT, PT, R{q2}, -0x1, RZ"),
                     Row(f"ISETP.LT.U32.AND {ps}, PT, R{q0}, {hex(b.bytes)}, {gtext}"),
                     Row(f"ISETP.EQ.U32.AND {ps}, PT, R{q2}, RZ, {ps}"),
                     Row(f"PLOP3.LUT {pany}, PT, {pany}, {ps}, PT, {hex(_plop_lut(lambda a, b, c: a or b))}, 0x0")]
            rows += _set_rows(kit, q0, ps, pc, amap.log2k, nbytes, access, base_word + r_off // 4,
                              (w_off - r_off) // 4)
        outside = lambda a, b, c: (a != g[0]) and not b
        rows.append(Row(f"PLOP3.LUT {pc}, PT, {g[1]}, {pany}, PT, {hex(_plop_lut(outside))}, 0x0"))
    else:
        r_off, w_off, _words = offs["shared"]
        rows.append(Row(f"ISETP.LT.U32.AND {ps}, PT, R{ra}, {hex(amap.shared_bytes)}, {gtext}"))
        rows += _set_rows(kit, ra, ps, pc, 0, nbytes, access, base_word + r_off // 4, (w_off - r_off) // 4)
        outside = lambda a, b, c: (a != g[0]) and not b
        rows += [Row(f"PLOP3.LUT {pc}, PT, {g[1]}, {ps}, PT, {hex(_plop_lut(outside))}, 0x0"),
                 Row(f"MOV R{rb}, RZ")]
    # the list: an address in no buffer (or past the shared window), counted in the head, kept while there is
    # room, as entry k at offs["entries"] + 16 k, past the buffers' pointers (decode reads it there)
    info = list_info(nbytes, access, form.get("space") or "global")
    first = offs["entries"]
    rows += [Row(f"@{pc} MOV R{q0}, UR{A0}"),
             Row(f"@{pc} MOV R{q1}, UR{A1}", {"stall": MAP_ADDR_STALL}, floor=True),
             Row(f"@{pc} MOV R{q3}, {hex(base_word)}"),
             Row(f"@{pc} IMAD.WIDE.U32 R{q0}, R{q3}, 0x4, R{q0}"),
             Row(f"@{pc} MOV R{q2}, 0x1"),
             Row(f"@{pc} ATOMG.E.ADD.STRONG.GPU PT, R{q3}, desc[UR{D}][R{q0}.64], R{q2}"),
             Row(f"ISETP.LT.U32.AND {pc}, PT, R{q3}, {hex(amap.list_cap)}, {pc}"),
             Row(f"@{pc} IMAD.WIDE.U32 R{q0}, R{q3}, 0x10, R{q0}"),
             Row(f"@{pc} STG.E.64 desc[UR{D}][R{q0}.64+{hex(first)}], R{ra}"),
             Row(f"@{pc} MOV R{q2}, {hex(probe.row)}"),
             Row(f"@{pc} MOV R{q3}, {hex(info)}"),
             Row(f"@{pc} STG.E.64 desc[UR{D}][R{q0}.64+{hex(first + 8)}], R{q2}"),
             Row(f"R2P PR, R{rsv}, {hex(mask)}")]
    return rows


def _tma_probe_rows(kit: Kit, amap, layout: Layout, probe) -> List[Row]:
    """A TMA row's probe (addrmap's TMA entries): the lowest lane of those that run the row, once per copy,
    takes the next TMA entry while the cap allows and writes {row, info, map pair, shared tile, coordinates}
    and the map's leading words, read under the kernel's descriptor as a trace's map record reads them (the
    MOV of each address's high half pinned, MAP_ADDR_STALL). The row is unguarded (addrmap.probes)."""
    from .addrmap import TMA_ENTRY_BYTES, TMA_OP_CODES, TMA_WORDS_OFF
    form = probe.form
    q, (ra, rb), rsv = kit.r_quad, (kit.r_addr, kit.r_addr + 1), kit.r_lane
    q0, q1, q2, q3 = q, q + 1, q + 2, q + 3
    A0, A1, D = kit.ur_addr, kit.ur_addr + 1, kit.ur_meta
    m, smem = int(form["map"][2:]), form["smem"]
    pl = "P0"
    head_word = layout.addrmap_off // 4
    entry = layout.addrmap_off + amap.offsets()["tma"]
    info = TMA_OP_CODES[form["op"]] | form["rank"] << 4
    words = _tensormap.words_read(amap.arch)
    pinned = {"stall": MAP_ADDR_STALL}
    rows = [Row(f"P2R R{rsv}, PR, RZ, 0x1"),
            # the leader: the lowest lane of the warp's lanes here
            Row(f"VOTE.ANY R{q0}, PT, PT"),
            Row(f"S2R R{q3}, SR_LANEID"),
            Row(f"IADD3 R{q1}, PT, PT, RZ, -R{q0}, RZ"),
            Row(f"LOP3.LUT R{q1}, R{q1}, R{q0}, RZ, 0xc0, !PT"),
            Row(f"MOV R{q2}, 0x1"),
            Row(f"SHF.L.U32 R{q2}, R{q2}, R{q3}, RZ"),
            Row(f"ISETP.EQ.U32.AND {pl}, PT, R{q1}, R{q2}, PT"),
            # its entry: the head's second word counts the copies
            Row(f"@{pl} MOV R{q0}, UR{A0}"),
            Row(f"@{pl} MOV R{q1}, UR{A1}", pinned, floor=True),
            Row(f"@{pl} MOV R{q3}, {hex(head_word + 1)}"),
            Row(f"@{pl} IMAD.WIDE.U32 R{q0}, R{q3}, 0x4, R{q0}"),
            Row(f"@{pl} MOV R{q2}, 0x1"),
            Row(f"@{pl} ATOMG.E.ADD.STRONG.GPU PT, R{q3}, desc[UR{D}][R{q0}.64], R{q2}"),
            Row(f"ISETP.LT.U32.AND {pl}, PT, R{q3}, {hex(amap.tma_cap)}, {pl}"),
            Row(f"@{pl} MOV R{q0}, UR{A0}"),
            Row(f"@{pl} MOV R{q1}, UR{A1}", pinned, floor=True),
            Row(f"@{pl} IMAD.WIDE.U32 R{q0}, R{q3}, {hex(TMA_ENTRY_BYTES)}, R{q0}"),
            Row(f"@{pl} MOV R{q2}, {hex(probe.row)}"),
            Row(f"@{pl} MOV R{q3}, {hex(info)}"),
            Row(f"@{pl} STG.E.64 desc[UR{D}][R{q0}.64+{hex(entry)}], R{q2}"),
            Row(f"@{pl} MOV R{q2}, UR{m}"),
            Row(f"@{pl} MOV R{q3}, UR{m + 1}"),
            Row(f"@{pl} STG.E.64 desc[UR{D}][R{q0}.64+{hex(entry + 8)}], R{q2}"),
            Row(f"@{pl} MOV R{q2}, {smem}"),
            Row(f"@{pl} STG.E desc[UR{D}][R{q0}.64+{hex(entry + 16)}], R{q2}")]
    for c, reg in enumerate(form["coords"]):
        rows += [Row(f"@{pl} MOV R{q2}, {reg}"),
                 Row(f"@{pl} STG.E desc[UR{D}][R{q0}.64+{hex(entry + 20 + 4 * c)}], R{q2}")]
    rows += [Row(f"@{pl} MOV R{ra}, UR{m}"), Row(f"@{pl} MOV R{rb}, UR{m + 1}", pinned, floor=True)]
    for w in range(words):
        v = (q2, q3)[w & 1]
        rows += [Row(f"@{pl} LD.E R{v}, desc[UR{D}][R{ra}.64+{hex(4 * w)}]" if w else
                     f"@{pl} LD.E R{v}, desc[UR{D}][R{ra}.64]"),
                 Row(f"@{pl} STG.E desc[UR{D}][R{q0}.64+{hex(entry + TMA_WORDS_OFF + 4 * w)}], R{v}")]
    return rows + [Row(f"R2P PR, R{rsv}, 0x1")]


def _address_rows(form: dict, ra: int, rb: int, tmp: int, pc: str, wide: bool) -> List[Row]:
    """The address each lane names, into R{ra} (and R{rb}, its high word, for a wide form): the form's terms
    (a pair is high << 32 | low, a single register zero-extended) plus its immediate, summed with each carry
    (a carry is the low word's sum below the term added)."""
    terms = form_terms(form)
    imm = int(form.get("imm") or 0)
    rows: List[Row] = []
    if not wide:
        rows.append(Row(f"MOV R{ra}, {hex(imm & 0xFFFFFFFF)}"))
        for t in terms:
            rows.append(Row(f"IADD3 R{ra}, PT, PT, R{ra}, {t[0]}, RZ"))
        return rows

    def add_low(v: str) -> None:
        rows.extend([Row(f"IADD3 R{ra}, PT, PT, R{ra}, {v}, RZ"),
                     Row(f"ISETP.LT.U32.AND {pc}, PT, R{ra}, {v}, PT"),
                     Row(f"@{pc} IADD3 R{rb}, PT, PT, R{rb}, 0x1, RZ")])

    first, rest = terms[0], terms[1:]
    rows += [Row(f"MOV R{ra}, {first[0]}"), Row(f"MOV R{rb}, {first[1] if len(first) == 2 else 'RZ'}")]
    for t in rest:
        add_low(t[0])
        if len(t) == 2:
            rows.append(Row(f"IADD3 R{rb}, PT, PT, R{rb}, {t[1]}, RZ"))
    if imm:
        add_low(hex(imm & 0xFFFFFFFF))
        if imm < 0:
            rows.append(Row(f"IADD3 R{rb}, PT, PT, R{rb}, -0x1, RZ"))
        elif imm >> 32:
            rows.append(Row(f"IADD3 R{rb}, PT, PT, R{rb}, {hex(imm >> 32)}, RZ"))
    return rows


def _set_rows(kit: Kit, off: int, ps: str, pc: str, log2k: int, nbytes: int, access: str, first_word: int,
              write_delta: int) -> List[Row]:
    """Set the bits of the bytes at offset R{off} in a bitmap whose first word sits ``first_word`` words
    past the trace buffer's base (the read bitmap; the write bitmap ``write_delta`` words later), for the
    lanes in ``ps``: a bit per ``2**log2k`` bytes, test-then-set (the word's load, then REDG.E.OR only where
    a bit is missing). An aligned access of ``nbytes`` sets ``max(1, nbytes >> log2k)`` bits of one word."""
    q0, q1, q2, q3 = kit.r_quad, kit.r_quad + 1, kit.r_quad + 2, kit.r_quad + 3
    A0, A1, D = kit.ur_addr, kit.ur_addr + 1, kit.ur_meta
    ones = (1 << max(1, nbytes >> log2k)) - 1
    rows: List[Row] = []
    bit = off
    if log2k:
        rows.append(Row(f"@{ps} SHF.R.U32.HI R{q1}, RZ, {hex(log2k)}, R{off}"))
        bit = q1
    rows += [Row(f"@{ps} LOP3.LUT R{q2}, R{bit}, 0x1f, RZ, 0xc0, !PT"),
             Row(f"@{ps} MOV R{q3}, {hex(ones)}"),
             Row(f"@{ps} SHF.L.U32 R{q2}, R{q3}, R{q2}, RZ"),                # the access's bits in its word
             Row(f"@{ps} SHF.R.U32.HI R{q3}, RZ, 0x5, R{bit}"),
             Row(f"@{ps} IADD3 R{q3}, PT, PT, R{q3}, "
                 f"{hex(first_word + (write_delta if access == 'write' else 0))}, RZ"),
             Row(f"@{ps} MOV R{q0}, UR{A0}"),
             Row(f"@{ps} MOV R{q1}, UR{A1}", {"stall": MAP_ADDR_STALL}, floor=True),
             Row(f"@{ps} IMAD.WIDE.U32 R{q0}, R{q3}, 0x4, R{q0}")]
    sides = ["read", "write"] if access == "read-write" else [access]
    for k, _side in enumerate(sides):
        if k:
            rows += [Row(f"@{ps} MOV R{q3}, {hex(write_delta)}"),
                     Row(f"@{ps} IMAD.WIDE.U32 R{q0}, R{q3}, 0x4, R{q0}")]
        rows += [Row(f"@{ps} LDG.E R{q3}, desc[UR{D}][R{q0}.64]"),
                 Row(f"@{ps} LOP3.LUT R{q3}, R{q2}, R{q3}, RZ, 0x30, !PT"),   # the bits not yet set
                 Row(f"ISETP.NE.U32.AND {pc}, PT, R{q3}, RZ, {ps}"),
                 Row(f"@{pc} REDG.E.OR.STRONG.GPU desc[UR{D}][R{q0}.64], R{q2}")]
    return rows


def _store(kit: Kit, op: str, addr: int, src: int, off: int = 0) -> Row:
    """A record store ``op [R{addr}.64+off], R{src}``; on sm_80/sm_89 it names ``desc[UR{ur_desc}]``
    (build_program ships ptxas's word for it). Elsewhere nvdisasm prints the assembler's ``[R.64]`` as
    ``[R.64+URZ]``."""
    imm = f"+{hex(off)}" if off else ""
    if kit.ur_desc is not None:
        return Row(f"{op} desc[UR{kit.ur_desc}][R{addr}.64{imm}], R{src}")
    return Row(f"{op} [R{addr}.64{imm}], R{src}", ledger=f"{op} [R{addr}.64+URZ{imm}], R{src}")


def _load(dst: int, addr: int, off: int, desc: int) -> Row:
    """A generic 32-bit load ``LD.E R{dst}, desc[UR{desc}][R{addr}.64+off]`` under the kernel's memory
    descriptor, as ptxas spells one on sm_90a and later."""
    imm = f"+{hex(off)}" if off else ""
    return Row(f"LD.E R{dst}, desc[UR{desc}][R{addr}.64{imm}]")


def _vote_rows(kit: Kit, guard: Guard) -> List[Row]:
    """The executed-lane mask under the row's guard: the vector profile's into R{r_quad + 1}, which each lane
    holds for itself across the row, the others' into ``ur_mask``. A mask held in a UR across the row is the
    whole warp's, so on a diverged warp another path's vote can overwrite it before this path's record
    stores it, and the record carries the other path's lanes with nothing to show it. A uniform guard
    reaches the VOTE through P0, which R{r_quad + 2} saves and gives back (the meta rows write that register
    only later), as _probe_rows borrows its predicates."""
    if kit.profile == PROFILE_VECTOR:
        m, s = kit.r_quad + 1, kit.r_quad + 2
        if guard.kind == "P":
            return [Row(f"VOTE.ANY R{m}, PT, {'!' if guard.negated else ''}P{guard.index}")]
        if guard.kind == "UP":
            lut = _plop_lut(lambda a, b, c: c != guard.negated)
            return [Row(f"P2R R{s}, PR, RZ, 0x1"),
                    Row(f"PLOP3.LUT P0, PT, PT, PT, UP{guard.index}, {hex(lut)}, 0x0"),
                    Row(f"VOTE.ANY R{m}, PT, P0"),
                    Row(f"R2P PR, R{s}, 0x1")]
        return [Row(f"VOTE.ANY R{m}, PT, PT")]
    m = kit.ur_mask
    if guard.kind == "P":
        return [Row(f"VOTEU.ANY UR{m}, UPT, {'!' if guard.negated else ''}P{guard.index}")]
    if guard.kind == "UP":
        # a uniform guard runs all lanes or none: zero the vote when it is false
        return [Row(f"VOTEU.ANY UR{m}, UPT, PT"),
                Row(f"@{'' if guard.negated else '!'}UP{guard.index} UMOV UR{m}, URZ")]
    return [Row(f"VOTEU.ANY UR{m}, UPT, PT")]


# The register class a record's value is read from: a read record (§3b) reads its register as a write
# record of that class does; UP and notes carry no value.
_VALUE_CLASS = {KIND_R: "R", KIND_AR: "R", KIND_P: "P", KIND_UR: "UR", **READ_CLASS}


def _value_rows(kit: Kit, slot: Slot) -> List[Row]:
    """The row's value on its way to the record (vector: the quad's first register; USTGR: the lane block)."""
    cls = _VALUE_CLASS.get(slot.kind)
    if kit.profile == PROFILE_VECTOR:
        q = kit.r_quad
        if cls == "R":
            return [Row(f"MOV R{q}, R{slot.reg}")]
        if cls == "P":
            return [Row(f"VOTE.ANY R{q}, PT, P{slot.reg}")]
        if cls == "UR":
            return [Row(f"MOV R{q}, UR{slot.reg}")]
        return [Row(f"MOV R{q}, RZ")]                 # UP and notes carry no value
    # USTGR: the value goes to [slot + 4 lane] through a per-lane vector address
    a, ln, t, d = kit.ur_addr, kit.r_lane, kit.r_tmp, kit.r_addr
    addr = Row(f"IADD3 R{d}, PT, PT, R{ln}, UR{a}, RZ")
    store = lambda src: _store(kit, "STG.E", d, src)
    if cls == "R":
        return [addr, store(slot.reg)]
    if cls == "P":
        return [Row(f"VOTE.ANY R{t}, PT, P{slot.reg}"), addr, store(t)]
    if cls == "UR":
        return [Row(f"MOV R{t}, UR{slot.reg}"), addr, store(t)]
    return []


def _dead_rows(kit: Kit, slot: Slot, site: DeadSite, first: bool) -> List[Row]:
    """One dead-profile record up to the counter rows: the lane's slot address in the site's pair, the
    value, then {mask, id, cnt} at the slot base + 0xa0. ``first``: the place's first record, which sets
    the pair's high word and the fourth register's lane offset that later ones reuse."""
    a, p, x, ln = kit.ur_addr, site.pair, site.x, site.lane
    rows: List[Row] = []
    if first:
        rows.append(Row(f"MOV R{p + 1}, UR{a + 1}"))
    lane = x if ln is None else ln
    if first or ln is None:
        rows += [Row(f"S2R R{lane}, SR_LANEID"), Row(f"SHF.L.U32 R{lane}, R{lane}, 0x2, RZ")]
    rows.append(Row(f"IADD3 R{p}, PT, PT, R{lane}, UR{a}, RZ"))
    if slot.kind in (KIND_R, KIND_AR):
        rows.append(_store(kit, "STG.E", p, slot.reg))
    elif slot.kind == KIND_P:
        rows += [Row(f"VOTE.ANY R{x}, PT, P{slot.reg}"), _store(kit, "STG.E", p, x)]
    elif slot.kind == KIND_UR:
        rows += [Row(f"MOV R{x}, UR{slot.reg}"), _store(kit, "STG.E", p, x)]
    rows.append(Row(f"MOV R{p}, UR{a}"))
    for off, src in ((META_OFF_USTGR, f"UR{kit.ur_mask}"), (META_OFF_USTGR + 4, hex(slot.id)),
                     (META_OFF_USTGR + 8, f"UR{kit.ur_cnt}")):
        rows += [Row(f"MOV R{x}, {src}"),
                 Row(f"STG.E [R{p}.64+{hex(off)}], R{x}", ledger=f"STG.E [R{p}.64+URZ+{hex(off)}], R{x}")]
    return rows


def _meta_rows(kit: Kit, slot: Slot, layout: Layout) -> List[Row]:
    a = kit.ur_addr
    if kit.profile == PROFILE_DEAD:
        rows = []                                     # _dead_rows wrote the meta words
    elif kit.held:
        # the vote left the mask in R{q+1}; the claim rows leave the count in R{q+3} and the address in R{d}
        q, d = kit.r_quad, kit.r_addr
        return _held_claim_rows(kit, layout) + [
            Row(f"MOV R{q + 2}, {hex(slot.id)}"), _store(kit, "STG.E.128", d, q)]
    elif kit.profile == PROFILE_VECTOR:
        # the vote left the mask in R{q+1}
        q, d = kit.r_quad, kit.r_addr
        rows = [Row(f"MOV R{q + 2}, {hex(slot.id)}"),
                Row(f"MOV R{q + 3}, UR{kit.ur_cnt}"),
                Row(f"IADD3 R{d}, PT, PT, R{kit.r_lane}, UR{a}, RZ"),
                _store(kit, "STG.E.128", d, q)]
    else:
        # The id write is pinned at USTGR_FRESH: a USTGR reads its uniform operands late. Each of the
        # three stores arms sb_u on its read side, and the NOP waits before the counter and address change.
        rows = [Row(f"UMOV UR{kit.ur_id}, {hex(slot.id)}", _pin(USTGR_FRESH, yld=0))]
        for off, ur in ((META_OFF_USTGR, kit.ur_mask), (META_OFF_USTGR + 4, kit.ur_id),
                        (META_OFF_USTGR + 8, kit.ur_cnt)):
            rows.append(Row(f"{USTGR} [UR{a}+{hex(off)}], UR{ur}", _epi.ustgr_ctrl(kit.sb_u)))
        rows.append(Row("NOP", _epi.wait_ctrl(kit.sb_u)))
    return rows + _counter_rows(kit, layout)


def _map_rows(kit: Kit, slot: Slot, layout: Layout, words: int, arch: str) -> List[Row]:
    """A TMA row's map record (vector profile, §3d): quad l of the slot holds {map word l, mask, id, cnt} for
    l below ``words``. One lane often runs a TMA row, so every lane that runs it writes every quad (the same
    bytes) at the slot base. The quad's top pair carries the map's address for each load, then the id and
    count for the store, since the kit has no other free R pair.

    Each load reads its address at least MAP_ADDR_STALL cycles after the MOV of its high half. The copy is
    filled in exact mode, whose floor for that window on sm_90a (4 cycles, 6 for the low half) sits below
    the nvidia_mimicry floor its own audit checks: there the load read the high half stale, which held the
    previous record's count, and an H100 faulted (CUDA_ERROR_ILLEGAL_ADDRESS, docs/SASS_TRACE.md §3d). The
    address cannot come from the map's uniform registers instead: the control-law gate keeps the copy's
    memory rows on R addresses.

    The loads name the kernel's own memory descriptor, as ptxas spells a generic load on sm_90a and later.
    It goes to the kit's address pair, which is free here: its low word is copied to R{d} first and the
    counter rows rewrite it, and the vector profile reads its high word only in the prologue. A
    fixed-latency ULDC (sm_90a) holds by its stall, as the prologue's does."""
    if kit.held:
        raise SasstraceError("sasstrace_form", f"row {slot.row} has a map record, which the held kit cannot "
                                               "write (plan bug: plan_instrumentation drops them)")
    q, d, m, a = kit.r_quad, kit.r_addr, slot.reg, kit.ur_addr
    load = _spell.lower(f"LDCU.64 UR{a}, c[0x0][{hex(kit.mem_desc)}]", arch)
    rows = [Row(f"MOV R{d}, UR{a}"),
            Row(load, _epi.alu_ctrl(ULDC_FIXED_STALL) if fixed_latency(root_of(load), arch) else None)]
    for word in range(words):
        rows += [Row(f"MOV R{q + 2}, UR{m}"),
                 Row(f"MOV R{q + 3}, UR{m + 1}", {"stall": MAP_ADDR_STALL}, floor=True),
                 _load(q, q + 2, 4 * word, a),
                 Row(f"MOV R{q + 2}, {hex(slot.id)}"), Row(f"MOV R{q + 3}, UR{kit.ur_cnt}"),
                 _store(kit, "STG.E.128", d, q, LANE_BYTES * word)]
    return rows + _counter_rows(kit, layout)


def _counter_rows(kit: Kit, layout: Layout) -> List[Row]:
    """The count and the next slot's address. ``newest`` wraps: slot ``cnt & (slots - 1)``. ``first``
    stops at the last slot S = slots - 1: slot ``cnt`` while ``cnt < slots``, else S, so the first S records
    stay and the last slot takes every later one, whose count says how many the ring dropped (§2). With
    ``h = cnt >> log2(slots)`` (below 2^28), ``h + 0x7fffffff`` has its sign bit set exactly when ``h`` is
    not zero, so ``m`` is all ones once the ring is full and the slot is ``S & (cnt | m)``: no predicate,
    and right for every 32-bit count. ``m`` borrows the address register, which the next row rewrites and
    every record row that read it has already read (a USTGR's late read waits behind its barrier)."""
    a, c = kit.ur_addr, kit.ur_cnt
    # When the prologue returned T to the kernel, compute the slot in the expired address.
    # Each row consumes the previous value before replacing it, including the sign mask above.
    t = a if kit.ur_t in kit.prologue_only else kit.ur_t
    last = layout.slots - 1
    rows = [Row(f"UIADD3 UR{c}, UPT, UPT, UR{c}, 0x1, URZ")]
    if layout.keep == KEEP_FIRST:
        rows += [Row(f"USHF.R.U32.HI UR{t}, URZ, {hex(last.bit_length())}, UR{c}"),
                 Row(f"UIADD3 UR{t}, UPT, UPT, UR{t}, 0x7fffffff, URZ"),
                 Row(f"USHF.R.S32.HI UR{a}, URZ, 0x1f, UR{t}"),
                 # 0xc8: b & (a | c), with a = cnt, b = S, c = m
                 Row(f"ULOP3.LUT UR{t}, UR{c}, {hex(last)}, UR{a}, 0xc8, !UPT")]
    else:
        rows.append(Row(f"ULOP3.LUT UR{t}, UR{c}, {hex(last)}, URZ, 0xc0, !UPT"))
    rows.append(Row(f"UIMAD UR{a}, UR{t}, {hex(layout.slot_bytes)}, UR{kit.ur_base_lo}"))
    return rows


def _held_claim_rows(kit: Kit, layout: Layout) -> List[Row]:
    """The held kit's record claims its slot, then forms the slot's address in vector registers: the count
    read into R{r_quad + 3}, the quad's count word, and advanced in the very next row, then R{r_addr} =
    R{r_lane} (the ring base plus the lane's offset) + slot * slot_bytes, the slot in R{r_tmp}. The slot is
    _counter_rows' own, ``cnt & (slots - 1)`` for ``newest`` and ``S & (cnt | m)`` for ``first``, and
    comes from the count the record stores. No record leaves an address for the next: the count is the
    warp's, but a lane that skipped a record on a diverged path never ran its rows, so an address kept in R
    would be stale there.

    The count is the warp's too, so a read of it and its increment are two steps that another path of a
    diverged warp can run between; each path that does takes the same count, and the two records share a
    slot, which the decoder refuses where they differ and reads as one record where they agree (one row, its
    guard false on every lane), the other lost (the count once went up only after the
    store, nine rows and a memory row after the read). The increment does not depend on the read, so the two issue back to back
    with no row, wait or store between them: the narrowest claim a uniform count allows. A claim no
    interleaving can split needs a memory atomic or a decoder that splits a shared slot."""
    n, t, d, lb = kit.r_quad + 3, kit.r_tmp, kit.r_addr, kit.r_lane
    c = kit.ur_cnt
    last = layout.slots - 1
    rows = [Row(f"MOV R{n}, UR{c}"), Row(f"UIADD3 UR{c}, UPT, UPT, UR{c}, 0x1, URZ")]
    if layout.keep == KEEP_FIRST:
        rows += [Row(f"SHF.R.U32.HI R{t}, RZ, {hex(last.bit_length())}, R{n}"),
                 Row(f"IADD3 R{t}, PT, PT, R{t}, 0x7fffffff, RZ"),
                 Row(f"SHF.R.S32.HI R{t}, RZ, 0x1f, R{t}"),
                 # 0xfc: a | b, the sign mask m or the count
                 Row(f"LOP3.LUT R{t}, R{t}, R{n}, RZ, 0xfc, !PT"),
                 Row(f"LOP3.LUT R{t}, R{t}, {hex(last)}, RZ, 0xc0, !PT")]
    else:
        rows.append(Row(f"LOP3.LUT R{t}, R{n}, {hex(last)}, RZ, 0xc0, !PT"))
    rows.append(Row(f"IMAD R{d}, R{t}, {hex(layout.slot_bytes)}, R{lb}"))
    return rows


_target_addr = _dc.target_addr


def build_program(facts, kit: Kit, layout: Layout, slots: Sequence[Slot], *,
                  arch: str, grid, block, param_slot: int,
                  rows: Sequence[int],
                  scratch: Tuple[int, int, int] = PROLOGUE_SCRATCH,
                  calls: Optional[Dict[int, int]] = None,
                  syscalls: Optional[Dict[int, int]] = None,
                  fence: str = FENCE_NONE,
                  jump_tables: Optional[Dict[int, JumpTable]] = None,
                  sites: Optional[Dict[Tuple[int, str], DeadSite]] = None,
                  spill_bytes: int = 0, amap=None, probes=None) -> Program:
    """The whole insertion: prologue and copy. ``rows`` are the ascending original rows the copy carries,
    ``calls`` ``{CALL row: return-pc baking row}``, ``syscalls`` ``{CALL row: LEPC row}``, ``fence`` follows
    each recorded row's stores, ``jump_tables`` the proven tables the copy redispatches, ``sites`` the dead
    profile's scratch per place (sites.pick), ``spill_bytes`` S, the bytes its spilled victims' frame slots
    take (the frame grows by S, so slot k lies at ``[R1 - S + 4k]``). An address map (``amap``,
    addrmap.AddrMap, with ``probes`` {row: [addrmap.Probe]}) records nothing: each probe runs before its row."""
    rows = list(rows)
    probes = dict(probes or {})
    if amap is not None and (slots or kit.profile != PROFILE_VECTOR or kit.held or not layout.addrmap_bytes):
        raise SasstraceError("sasstrace_form", "an address map's copy records no slot, takes the vector "
                                               "profile's full kit (its probes hold the setup's URs, which "
                                               "the held kit gives back) and its layout's map region (plan bug)")
    sites = dict(sites or {})
    read = next((s for s in slots if s.is_read), None)
    if read is not None and kit.profile == PROFILE_DEAD:
        raise SasstraceError(
            "sasstrace_form",
            f"the dead profile records no read, yet row {read.row} has a read slot (plan bug: the plan "
            "falls back to reads none there)")
    map_slot = next((s for s in slots if s.kind == KIND_MAP), None)
    map_words = _tensormap.words_read(arch)
    if map_slot is not None and (kit.profile != PROFILE_VECTOR or not map_words or kit.mem_desc is None):
        raise SasstraceError(
            "sasstrace_form",
            f"row {map_slot.row} has a map slot, which only the vector profile on an arch with a learned "
            f"tensor-map layout records, with the kernel's descriptor offset ({kit.profile}, {arch}, "
            f"descriptor {kit.mem_desc}: plan bug)")
    # records still to come per place: a spilling place restores its victims behind its last one
    left: Dict[Tuple[int, str], int] = {}
    if kit.profile == PROFILE_DEAD:
        missing = sorted({place_of(s) for s in slots} - set(sites))
        if missing:
            raise SasstraceError(
                "sasstrace_form",
                f"the dead profile has no scratch for the records at {missing[:4]} (plan bug: an "
                "untraced row's records must be dropped)")
        for s in slots:
            left[place_of(s)] = left.get(place_of(s), 0) + 1
        need = 1 + max((k for st in sites.values() for _r, k in st.spill), default=-1)
        if need and spill_bytes < _spill.frame_bytes(need):
            raise SasstraceError(
                "sasstrace_form",
                f"the dead profile spills into {need} frame slot(s) but the frame grows by only "
                f"{spill_bytes} bytes (plan bug)")
    dead_spans: Dict[Tuple[int, str], Tuple[int, int, Tuple[int, ...]]] = {}
    spills: Dict[Tuple[int, str], Tuple[Tuple[int, int, int, int], ...]] = {}
    stl_at: Dict[Tuple[int, str], List[int]] = {}
    jump_tables = dict(jump_tables or {})
    calls = dict(calls or {})
    syscalls = dict(syscalls or {})
    # the prologue first: its length places the copy, whose return pcs are absolute
    pro, ob, cb = prologue_rows(kit, layout, arch=arch, grid=grid, block=block,
                                param_slot=param_slot, scratch=scratch, amap=amap)
    copy_pc0 = 16 * (len(pro) + len(facts.texts))
    in_copy = set(rows)
    # an async row's values sit before or after its wait's copy (model.Slot.placed); a row's read records
    # sit between its vote and the row itself (§3b)
    by_row: Dict[int, List[Slot]] = {}
    before: Dict[int, List[Slot]] = {}
    reads_at: Dict[int, List[Slot]] = {}
    for s in slots:
        if s.is_read:
            reads_at.setdefault(s.row, []).append(s)
        elif s.at is not None and s.at[1] == "before":
            before.setdefault(s.at[0], []).append(s)
        else:
            by_row.setdefault(s.placed, []).append(s)
    for w in set(before) | {s.placed for s in slots if s.at is not None}:
        if w not in in_copy:
            raise SasstraceError(
                "sasstrace_form",
                f"an asynchronous row's values are placed at row {w}, which the "
                f"copy does not carry (plan bug)")

    def records(put, ss: Sequence[Slot]) -> None:
        # one place per call (its own records, or an async row's at its wait)
        for s in ss:
            if kit.profile == PROFILE_DEAD:
                place = place_of(s)
                span = dead_spans.get(place)
                if span is None:
                    # each victim's value goes to its frame slot before a record row writes it
                    stl_at[place] = [put(Row(_spill.stl_text(spill_bytes, k, v)))
                                     for v, k in sites[place].spill]
                got = [put(r) for r in _dead_rows(kit, s, sites[place], span is None)
                       + _meta_rows(kit, s, layout)]
                dead_spans[place] = (got[0] if span is None else span[0], got[-1], sites[place].regs)
                left[place] -= 1
                continue
            rows_of = (_map_rows(kit, s, layout, map_words, arch) if s.kind == KIND_MAP
                       else _value_rows(kit, s) + _meta_rows(kit, s, layout))
            for r in rows_of:
                put(r)
        if ss and fence != FENCE_NONE:
            for t in FENCE_ROWS[fence]:
                put(Row(t))
        place = place_of(ss[0]) if ss and kit.profile == PROFILE_DEAD else None
        if place is not None and not left[place] and sites[place].spill:
            # behind the place's last record and its fence, each victim gets its value back
            back = [put(Row(_spill.ldl_text(spill_bytes, k, v))) for v, k in sites[place].spill]
            spills[place] = tuple((v, k, a, b) for (v, k), a, b in
                                  zip(sites[place].spill, stl_at[place], back))

    def before_row(i, text, put, is_target, is_jump_table):
        pre = before.get(i, [])
        if pre:
            # an async wait's values, read before the row carrying the wait by every lane that reaches it
            if is_target:
                raise SasstraceError(
                    "sasstrace_form",
                    f"row {i} carries an asynchronous row's values before it and a "
                    "branch lands on it (plan bug: the wait must not start a block)")
            for r in _vote_rows(kit, Guard("none")):
                put(r)
            records(put, pre)
        ss = by_row.get(i, [])
        post = [s for s in ss if s.at is not None]
        if post and (_target_addr(text) is not None
                     or root_of(text) in _dc.TRANSFER_ROOTS):
            raise SasstraceError(
                "sasstrace_form",
                f"row {i} ({text.strip()!r}) transfers control, so values placed "
                f"after it would run on one path only (plan bug)")
        if is_jump_table and (ss or post):
            raise SasstraceError(
                "sasstrace_form",
                f"row {i} ({text.strip()!r}) is a jump table's BRX, which writes "
                f"nothing, yet has records (plan bug)")

    def before_user(i, text, put):
        for p in probes.get(i, ()):
            for r in _probe_rows(kit, amap, layout, p, arch):
                put(r)
        if by_row.get(i) or reads_at.get(i):
            # the row's own guard, read before the row: a row may write its own guard
            for r in _vote_rows(kit, guard_of(text)):
                put(r)
        if reads_at.get(i):
            # what the row reads, as it reads it: every path into the row lands on the vote above
            records(put, reads_at[i])

    def after_user(i, text, put):
        ss = by_row.get(i, [])
        own = [s for s in ss if s.at is None]
        post = [s for s in ss if s.at is not None]
        records(put, own)
        if post:
            if guard_of(text).kind != "none":
                # the wait row's own vote read its guard; the values belong to every lane that reached it
                for r in _vote_rows(kit, Guard("none")):
                    put(r)
            records(put, post)

    got = _dc.copy_body(facts, rows, copy_pc0=copy_pc0, fail=_fail,
                        hooks=_dc.CopyHooks(before_row, before_user, after_user),
                        calls=calls, syscalls=syscalls, jump_tables=jump_tables,
                        rowfmt=_row_words)
    copy, copy_origin = got.copy, got.copy_origin
    copy_first, copy_user = got.copy_first, got.copy_user
    ret_bases, rebaked = got.ret_bases, got.rebaked
    # the inserted rows in the arch's spelling; copied user rows are nvdisasm's text already
    user_rows = set(copy_user.values())
    for k, r in enumerate(pro + copy):
        if k - len(pro) in user_rows:
            continue
        r.sass = _spell.lower(r.sass, arch)
        if r.ledger is not None:
            r.ledger = _spell.lower(r.ledger, arch)
        # sm_80/sm_89: a row of ours naming desc[URk] ships ptxas's word (bit 101 clear), which nvdisasm
        # prints without desc[URk] (kernelbox insert ptxas_desc)
        try:
            ptxas = _kregplan.ptxas_desc_rows([r.sass], arch)
        except KtimeError as e:
            raise _fail("arch", str(e)) from e
        if ptxas is not None:
            r.ptxas_desc = True
            r.ledger = _kregplan.desc_plain(r.declared)
    labels = {r.label: k for k, r in enumerate(copy) if r.label}
    return Program(prologue=pro, copy=copy, copy_origin=copy_origin,
                   copy_first=copy_first, copy_user=copy_user,
                   copy_labels=labels, orig_branch=ob, copy_branch=cb,
                   slots=list(slots), rebaked=rebaked, ret_bases=ret_bases,
                   dead_spans=dead_spans, spills=spills, spill_bytes=int(spill_bytes),
                   return_proof_origins=_dc.copy_origins(facts, got) if calls or syscalls else None)


_dispatch_rows = _dc.jump_table_rows


def _check_syscall_returns(facts, syscalls, copy, copy_first, copy_user) -> None:
    _dc.check_syscall_returns(facts, syscalls, copy, copy_first, copy_user, _fail, _row_words)


def recipe_ops(program: Program, facts, function: str) -> List[dict]:
    """The recipe operations in application order (ktime.dualcopy: the copy, then the prologue)."""
    return _dc.recipe_ops(program.prologue, program.copy,
                          orig_branch=program.orig_branch,
                          copy_branch=program.copy_branch, facts=facts,
                          function=function, fail=_fail,
                          copy_origins=program.copy_origins,
                          return_proof_origins=program.return_proof_origins)
