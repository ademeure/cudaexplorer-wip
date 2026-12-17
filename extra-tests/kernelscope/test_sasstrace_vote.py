"""SASS Trace: a record's lane mask on a diverged warp.

A record stores {value, mask, id, count} per lane, where the mask is the lanes that ran the row under its
guard, voted before the row. The vector profile's full kit voted it into a uniform register and copied it into
the quad after the row. A uniform register is the whole warp's, so when the warp had diverged, the other
path's vote could land between the two, and the record stored the other path's lanes with nothing to show it.
Each lane now holds the mask in the quad's own vector register from the vote to the store.
"""
import re
import struct
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sasstrace_sim as sim  # noqa: E402
from lineinfo_split.sasstrace import decode, emit, regs, slots  # noqa: E402
from lineinfo_split.sasstrace.model import KIND_R, Guard, Layout, Slot  # noqa: E402

ARCH = "sm_100a"
A, B = range(0, 16), range(16, 32)            #: the two paths of a warp that diverged
BASE = 0x40000                                #: the ring's low word, aligned to its size
HIGH = 0x7f                                   #: the ring's high word, which no record changes


def _full_kit(texts=tuple(f"UMOV UR{i}, 0x1" for i in range(16)) + ("EXIT",)):
    texts = list(texts)
    with slots.rw_classifier(ARCH) as (classify, _p, _r):
        kit = regs.choose_kit(texts, arch=ARCH, regcount=16, profile="vector", classify=classify, entry_live=())
    assert not kit.held and kit.ur_desc is None
    return kit


@pytest.mark.parametrize("guard, up0", [(Guard("none"), True), (Guard("P", 1), True),
                                        (Guard("P", 1, negated=True), True), (Guard("UP", 0), True),
                                        (Guard("UP", 0, negated=True), False)])
def test_each_path_of_a_diverged_warp_stores_its_own_mask(guard, up0):
    """Path A (lanes 0..15) votes, path B (lanes 16..31) votes and records, then A records. The decoder reads
    two whole records, B's in slot 0 and A's in slot 1, each with its own path's lanes that hold the guard as
    its mask, and the kernel's P0, which a uniform guard's vote borrows, is each lane's own again."""
    kit = _full_kit()
    layout = Layout(1 << 13, 1, profile="vector", keep="first")
    q, d = kit.r_quad, kit.r_addr
    vote = emit._vote_rows(kit, guard)
    record = emit._meta_rows(kit, Slot(0, KIND_R, 2), layout)
    # the prologue's end: each lane's offset in R{r_lane}, the ring's high word in R{d+1}, slot 0's address
    lanes = [{f"R{kit.r_lane}": 16 * n, f"R{d + 1}": HIGH, f"R{q}": n, "P0": n % 2 == 1, "P1": n % 3 != 0}
             for n in range(32)]
    ur = {f"UR{kit.ur_addr}": BASE, f"UR{kit.ur_base_lo}": BASE, f"UR{kit.ur_cnt}": 0, f"UR{kit.ur_t}": 0,
          "UP0": up0}
    stores = []
    sim.run(vote, A, lanes, ur, [])
    sim.run(vote, B, lanes, ur, [])
    sim.run(record, B, lanes, ur, stores)
    sim.run(record, A, lanes, ur, stores)
    raw = bytearray(layout.ring_bytes)
    for _n, addr, quad in stores:
        assert addr >> 32 == HIGH
        struct.pack_into("<4I", raw, (addr & 0xffffffff) - BASE, *quad)
    for slot, path in ((0, B), (1, A)):
        rec = decode._slot_vector(bytes(raw), slot * layout.slot_bytes, slot, layout.slots, 0, first=True)
        assert rec.seq == slot and rec.stored == sum(1 << n for n in path)
        assert rec.mask == sum(1 << n for n in path if _holds(guard, lanes[n], up0)), (guard, slot)
    assert all(lanes[n]["P0"] == (n % 2 == 1) for n in range(32))


def _holds(guard, lane, up0):
    if guard.kind == "P":
        return lane[f"P{guard.index}"] != guard.negated
    if guard.kind == "UP":
        return up0 != guard.negated
    return True


def test_the_vector_copy_holds_no_mask_in_a_uniform_register():
    """The whole copy: no vote writes a uniform register, and no record reads the mask back from one."""
    texts = ["@UP0 UMOV UR3, 0x5", "@!P1 MOV R2, 0x1", "MOV R3, 0x2", "EXIT"]
    kit = _full_kit(texts)
    with slots.rw_classifier(ARCH) as (classify, _p, _r):
        ss = slots.slot_plan(texts, [0, 1, 2], classify)
    f = types.SimpleNamespace(texts=texts, addrs=[0, 16, 32, 48], regcount=16, function="probe", his=None,
                              raw_texts=None, ics=None)
    f.origin = lambda i: hex(f.addrs[i])
    prog = emit.build_program(f, kit, Layout(1 << 13, 1, profile="vector"), ss, arch=ARCH, grid=(1, 1, 1),
                              block=(32, 1, 1), param_slot=0, rows=[0, 1, 2, 3])
    user = set(prog.copy_user.values())
    ours = [r.sass for k, r in enumerate(prog.copy) if k not in user]
    m = kit.r_quad + 1
    assert not [t for t in ours if t.startswith("VOTEU")]
    assert not [t for t in ours if f"UR{kit.ur_mask}" in t.replace(",", " ").split()], ours
    assert f"VOTE.ANY R{m}, PT, !P1" in ours and f"VOTE.ANY R{m}, PT, PT" in ours
    # every record store of the whole copy, user rows included, stores the mask its own vote left: no row
    # between the two writes R{m}
    copy = [r.sass for r in prog.copy]
    stores = [k for k, t in enumerate(copy) if t.startswith("STG.E.128 ")]
    assert len(stores) == 3
    for k in stores:
        v = max(j for j in range(k) if copy[j].startswith(f"VOTE.ANY R{m}, PT, "))
        assert not [t for t in copy[v + 1:k] if re.match(rf"\S+ R{m}\b", t)], copy[v:k + 1]
    s = kit.r_quad + 2
    k = ours.index("PLOP3.LUT P0, PT, PT, PT, UP0, 0xaa, 0x0")
    assert ours[k - 1:k + 3] == [f"P2R R{s}, PR, RZ, 0x1", "PLOP3.LUT P0, PT, PT, PT, UP0, 0xaa, 0x0",
                                 f"VOTE.ANY R{m}, PT, P0", f"R2P PR, R{s}, 0x1"]
