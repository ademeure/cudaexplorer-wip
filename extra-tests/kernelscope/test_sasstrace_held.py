"""The held kit: SASS Trace on a kernel that leaves too few uniform registers unnamed.

The vector kit holds a set of uniform registers no kernel row names across the whole copy, and some MXFP8 GEMMs name
76 to 79 of the 80, so they were refused. The held kit holds one, the record count, which stays uniform so records
on divergent paths take distinct slots, and its copy writes no other UR: a UR is the whole warp's, so a path the
warp diverged onto may keep a value in any UR the kernel names. The prologue borrows the rest dead on entry, before
the warp can diverge. Each record forms its address from the count in fresh vector registers, a uniform guard's vote
goes through a saved P0, and no tensor map is read.
"""
import re
import struct
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sasstrace_sim as sim  # noqa: E402
from lineinfo_split.sasstrace import decode, driver, emit, model, regs, slots  # noqa: E402
from lineinfo_split.sasstrace.model import KIND_R, Layout, SasstraceError  # noqa: E402

ARCH = "sm_100a"
#: every UR a kit may take but the descriptor pair UR4:UR5, which the kit never takes
TAKEABLE = [i for i in range(80) if i not in (4, 5)]


def _naming(urs):
    """A function whose rows name exactly ``urs``."""
    return [f"UMOV UR{i}, 0x1" for i in urs] + ["EXIT"]


def _kit(texts, entry_live=()):
    with slots.rw_classifier(ARCH) as (classify, _p, _r):
        return regs.choose_kit(texts, arch=ARCH, regcount=16, profile="vector", classify=classify,
                               entry_live=entry_live)


def _facts(rows):
    f = types.SimpleNamespace(texts=rows, addrs=list(range(0, 16 * len(rows), 16)), regcount=16,
                              function="probe", his=None, raw_texts=None, ics=None)
    f.origin = lambda i: hex(f.addrs[i])
    return f


def test_a_kernel_with_one_unnamed_uniform_register_gets_the_held_kit():
    kit = _kit(_naming(TAKEABLE[:-1]))                 # UR79 alone is never named
    assert kit.held and kit.ur_count == 79 and kit.ur_cnt == 79 and kit.record()["ur_count"] == 79
    # the prologue's seven are borrowed dead on entry, never the count or the descriptor pair
    assert len(kit.prologue_only) == 7 and not {4, 5, 79} & set(kit.prologue_only)
    # the quad, the pair, the ring base with the lane's offset, and the slot arithmetic: 8 fresh R
    assert kit.fresh_r == list(range(14, 22)) and kit.declared_regcount == 24
    # with no proof of what is live on entry the setup cannot borrow, so it refuses as the full kit does
    with pytest.raises(SasstraceError) as e:
        _kit(_naming(TAKEABLE[:-1]), entry_live=None)
    assert e.value.code == "sasstrace_ur_budget"
    # the boundary: five never named (two even pairs and one more) keep the full kit, four take the held one
    full = _kit(_naming(range(75)))
    assert not full.held and len(full.fresh_r) == 7
    assert _kit(_naming(range(76))).held


def test_a_kernel_that_names_every_uniform_register_refuses_in_plain_words():
    with pytest.raises(SasstraceError) as e:
        _kit(_naming(TAKEABLE))
    words = str(e.value)
    assert e.value.code == "sasstrace_ur_budget"
    assert "needs one that no kernel row names to count its records" in words
    assert "the held kit needs one left unnamed" in words
    # one unnamed, but too few dead on entry for the setup: the words say so and promise nothing of the count
    with pytest.raises(SasstraceError) as e:
        _kit(_naming(TAKEABLE[:-1]), entry_live=[f"UR{i}" for i in range(79)])
    assert "its setup needs 7 uniform registers dead on entry" in str(e.value)
    assert "needs one left unnamed" not in str(e.value)


def test_the_count_takes_a_never_named_register_that_leaves_the_setup_its_pairs():
    """UR0 and UR79 are never named. The count in UR79 would break the only other pair dead on entry
    (UR78:UR79), so the count takes UR0 and the setup gets UR2:UR3 and UR78:UR79 and three singles."""
    dead = {0, 2, 3, 6, 8, 10, 78, 79}
    live = [f"UR{i}" for i in TAKEABLE if i not in dead]
    texts = [f"MOV R0, {u}" for u in live] + _naming(sorted(dead - {0, 79}))
    kit = _kit(texts, entry_live=live)
    assert kit.held and kit.ur_count == 0
    assert set(kit.prologue_only) == dead - {0}


def test_a_held_kit_past_255_registers_refuses_with_a_fix_that_can_work():
    """At 248 registers the full kit's 7 fresh registers would fit (a declaration of 255), but the held kit's 8
    need 256. The other profiles need more uniform registers still, so the words name only fixes that work."""
    with slots.rw_classifier(ARCH) as (classify, _p, _r):
        with pytest.raises(SasstraceError) as e:
            regs.choose_kit(_naming(TAKEABLE[:-1]), arch=ARCH, regcount=248, profile="vector", classify=classify,
                            entry_live=())
    words = str(e.value)
    assert e.value.code == "sasstrace_regcount" and e.value.detail["declared"] == 256
    assert "leaves 1 of its uniform registers never named (UR4:UR5 aside)" in words
    assert "a kernel with fewer live registers" in words and "profile 'ustgr'" not in words
    # an explicit vector request through the driver keeps those words
    facts = types.SimpleNamespace(texts=_naming(TAKEABLE[:-1]), regcount=248, ctrl=None)
    with slots.rw_classifier(ARCH) as (classify, _p, _r):
        with pytest.raises(SasstraceError) as e:
            driver._pick_kit(facts, arch=ARCH, requested="vector", classify=classify, syscalls=False,
                             grid=(1, 1, 1), block=(32, 1, 1), entry_live=())
    assert str(e.value) == words


def _copy_of(texts, recorded):
    kit = _kit(texts)
    with slots.rw_classifier(ARCH) as (classify, _p, _r):
        ss = slots.slot_plan(texts, list(recorded), classify)
    prog = emit.build_program(_facts(texts), kit, Layout(1 << 13, 1, profile="vector"), ss, arch=ARCH,
                              grid=(1, 1, 1), block=(32, 1, 1), param_slot=0, rows=list(range(len(texts))))
    user = set(prog.copy_user.values())
    return kit, [r.sass for k, r in enumerate(prog.copy) if k not in user]


def test_the_held_copy_writes_no_uniform_register_but_the_count():
    """A row under a uniform guard on one path of a diverged warp. Whatever UR its
    record borrowed, one dead on that path's rows, the other path could still need, since the warp shares
    it. So the held copy names a UR only to read a recorded value (MOV R, URn) or as the count, and a uniform
    guard's vote goes through P0, saved in the quad's third register and given back."""
    head = _naming(TAKEABLE[:-1])[:-1]
    i = len(head)
    texts = head + ["@UP0 UMOV UR3, 0x5", "@!UP1 UMOV UR6, 0x7", "@P1 MOV R2, 0x1", "MOV R3, 0x2", "EXIT"]
    kit, ours = _copy_of(texts, range(i, i + 4))
    assert kit.held and kit.ur_count == 79
    for t in ours:
        for u in re.findall(r"\bUR(\d+)", t):
            # the count, or a recorded UR read into the quad's value register
            assert int(u) == 79 or (int(u) in (3, 6) and t == f"MOV R{kit.r_quad}, UR{u}"), t
    assert not [t for t in ours if t.startswith("VOTEU")]
    # a uniform predicate is the warp's too: our rows read one only as the PLOP3's source, and write none
    assert all(t.startswith("PLOP3.LUT P0, PT, PT, PT, ") for t in ours if re.search(r"\bUP\d\b", t)), ours
    m, s = kit.r_quad + 1, kit.r_quad + 2
    for guard, lut in (("UP0", "0xaa"), ("!UP1", "0x55")):
        vote = [f"P2R R{s}, PR, RZ, 0x1", f"PLOP3.LUT P0, PT, PT, PT, {guard.lstrip('!')}, {lut}, 0x0",
                f"VOTE.ANY R{m}, PT, P0", f"R2P PR, R{s}, 0x1"]
        k = ours.index(vote[1])
        assert ours[k - 1:k + 3] == vote, ours[k - 1:k + 3]
    assert f"VOTE.ANY R{m}, PT, P1" in ours and f"VOTE.ANY R{m}, PT, PT" in ours


#: a held kit laid out by hand: the quad R16..R19, the lane register R20 (the ring base plus lane * 16 after
#: the prologue), the slot register R21 and the address pair R22:R23
KIT = model.Kit(profile="vector", r_lane=20, r_tmp=21, r_quad=16, r_addr=22, ur_addr=8, ur_meta=10, ur_t=12,
                ur_base_lo=13, ur_n=14, declared_regcount=26, base_regcount=16,
                prologue_only=(8, 9, 10, 11, 12, 13, 14), ur_count=79)
BASE = 0x40000
HIGH = 0x7f << 32             #: the ring's high word, which the prologue puts in R23 and no record changes


@pytest.mark.parametrize("keep", ["first", "newest"])
def test_the_held_address_rows_take_the_full_kits_slot_from_the_count(keep):
    """A held record reads the count once, into the quad's count word R19, advances it, and forms its address
    from the count it read, in vector registers: R22 = R20 + slot * slot_bytes. The slot is _counter_rows':
    min(cnt, S) for a first ring, cnt mod slots for a newest one, for every 32-bit count, past 2^31 too."""
    layout = Layout(1 << 13, 1, keep=keep)
    rows = emit._held_claim_rows(KIT, layout)
    assert {w for r in rows for w in re.findall(r"\bUR\d+", r.sass)} == {"UR79"}
    assert all(r.control is None for r in rows)
    S = layout.slots - 1
    for cnt in (0, 1, S - 1, S, S + 1, 2 * S, 1 << 20, (1 << 31) - 1, 1 << 31, (1 << 31) + S, (1 << 32) - 1):
        g = {"R20": BASE, "R23": HIGH >> 32}
        sim.run(rows, [0], [g], {"UR79": cnt}, [])
        want = min(cnt, S) if keep == "first" else cnt % layout.slots
        assert g["R19"] == cnt and g["R22"] == BASE + want * layout.slot_bytes, (keep, cnt)


@pytest.mark.parametrize("keep", ["first", "newest"])
def test_records_after_a_divergent_branch_store_at_the_warps_slot(keep):
    """Lane 0 alone runs two records (an elected-lane branch), then the warp runs a
    third. The count is the warp's, so all 32 lanes store record 2, whole, in slot 2; an address kept in R from
    the record before would have sent lanes 1..31 to slot 0, over record 0, and the decode would refuse."""
    layout = Layout(1 << 13, 1, profile="vector", keep=keep)
    # the prologue's end, then each record's value and vote rows, which come before its meta rows
    lanes = [{"R20": BASE + 16 * n, "R22": BASE + 16 * n, "R23": HIGH >> 32, "R16": 0x9, "R17": 0x1}
             for n in range(32)]
    ur, stores = {"UR79": 0}, []
    rows = emit._meta_rows(KIT, model.Slot(0, KIND_R, 2), layout)
    sim.run(rows, [0], lanes, ur, [])
    sim.run(rows, [0], lanes, ur, [])
    sim.run(rows, range(32), lanes, ur, stores)
    assert ur["UR79"] == 3 and len(stores) == 32
    assert {quad[3] for _n, _a, quad in stores} == {2}
    assert [a - HIGH - BASE - 16 * n for n, a, _q in stores] == [2 * layout.slot_bytes] * 32


A, B = range(0, 16), range(16, 32)            #: the two paths of a warp that diverged


@pytest.mark.parametrize("keep", ["first", "newest"])
def test_each_path_of_a_diverged_warp_claims_a_slot_of_its_own(keep):
    """A held record once read the count, formed its address, stored, and only then advanced the count, so another
    path of a diverged warp that ran its record anywhere in between took the same count, and the two records shared a
    slot the decoder refuses. The count is the warp's, so no row can read and advance it in one step: the record
    claims its slot with the read and the increment in adjacent rows. Path A (lanes 0..15) stops at every other row
    of its record, path B (lanes 16..31) runs its whole record, then A finishes: the decoder reads two whole records
    in two slots, the first claimed in slot 0."""
    layout = Layout(1 << 13, 1, profile="vector", keep=keep)
    rows = emit._meta_rows(KIT, model.Slot(0, KIND_R, 2), layout)
    texts = [r.sass for r in rows]
    read = texts.index("MOV R19, UR79")
    add = next(k for k, t in enumerate(texts) if t.startswith("UIADD3 UR79, "))
    assert add == read + 1, texts             # the claim: nothing between the count's read and its increment
    assert sum("UR79" in t for t in texts) == 2, texts
    mask = {n: sum(1 << m for m in (A if n in A else B)) for n in range(32)}
    for k in range(len(rows) + 1):
        if k == add:
            continue                          # inside the claim
        lanes = [{"R20": BASE + 16 * n, "R23": HIGH >> 32, "R16": 0x100 + n, "R17": mask[n]} for n in range(32)]
        ur, stores = {"UR79": 0}, []
        sim.run(rows[:k], A, lanes, ur, stores)
        sim.run(rows, B, lanes, ur, stores)
        sim.run(rows[k:], A, lanes, ur, stores)
        assert ur["UR79"] == 2 and len(stores) == 32, k
        raw = bytearray(layout.ring_bytes)
        for _n, addr, quad in stores:
            struct.pack_into("<4I", raw, addr - HIGH - BASE, *quad)
        got = set()
        for slot in (0, 1):
            rec = decode._slot_vector(bytes(raw), slot * layout.slot_bytes, slot, layout.slots, 0,
                                      first=keep == "first")
            assert rec.lanes[16 if rec.stored >> 16 else 0] == (0x110 if rec.stored >> 16 else 0x100), k
            got.add((rec.seq, rec.stored, rec.mask))
        a_first = k > read                    # A read the count before B ran
        want = {(0 if a_first else 1, mask[0], mask[0]), (1 if a_first else 0, mask[16], mask[16])}
        assert got == want, (k, got)


def test_a_held_kits_register_refusal_offers_no_profile_short_of_uniform_registers(monkeypatch):
    """A register refusal must offer only profiles that can work. A kernel that took the held kit leaves too few
    uniform registers for ustgr's set and dead's, so its refusal offers neither. 60 registers: the held kit declares
    68, and a 1024-thread block fits an SM only at 64 or fewer."""
    monkeypatch.setattr(driver, "_schema_has", lambda arch, root: root == "USTGR")
    facts = types.SimpleNamespace(texts=_naming(TAKEABLE[:-1]), regcount=60, ctrl=None)
    with slots.rw_classifier(ARCH) as (classify, _p, _r):
        with pytest.raises(SasstraceError) as e:
            driver._pick_kit(facts, arch=ARCH, requested="vector", classify=classify, syscalls=False,
                             grid=(1, 1, 1), block=(1024, 1, 1), entry_live=())
    words = str(e.value)
    assert e.value.code == "sasstrace_regcount" and "60 -> 68" in words and "no block fits an SM" in words
    assert words.endswith("Fix: a kernel with fewer live registers"), words
