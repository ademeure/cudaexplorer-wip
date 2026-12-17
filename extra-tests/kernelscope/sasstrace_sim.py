"""A small model of a warp running SASS Trace's record rows, for the tests: each lane's vector registers and
predicates in a dict of its own, the uniform registers and predicates in one dict for the warp.

Only the forms the vector profile's vote and record rows use: any other row fails the test, and so does a
read of a register no row set. A path of a diverged warp is the list of lanes it runs, so a test interleaves
two paths by running their rows in turns."""
import re


def lop3(lut, a, b, c):
    return sum(((lut >> ((a >> k & 1) << 2 | (b >> k & 1) << 1 | (c >> k & 1))) & 1) << k for k in range(32))


def run(rows, on, regs_of, ur, stores):
    """Run ``rows`` on the lanes ``on`` (each lane's registers in ``regs_of[lane]``), each uniform row once on
    ``ur``, every operand as the row spells it; a store appends (lane, address, quad)."""
    def val(x, g):
        if x in ("RZ", "URZ"):
            return 0
        if x.startswith("UR"):
            return ur[x]
        if x.startswith("R"):
            return g[x]
        return int(x, 16) & 0xffffffff

    def holds(p, g):
        """A predicate operand: PT, Pn or !Pn on a lane, UPT, UPn or !UPn on the warp."""
        name = p.lstrip("!")
        v = True if name in ("PT", "UPT") else ur[name] if name.startswith("UP") else g[name]
        return v != p.startswith("!")

    def ballot(p):
        return sum(1 << n for n in on if holds(p, regs_of[n]))

    def alu(op, a, g):
        """The value an ALU row writes (its uniform form drops the U), or None for a form this model does not
        know."""
        if op == "MOV":
            return val(a[1], g)
        if op == "IMAD":
            return (val(a[1], g) * val(a[2], g) + val(a[3], g)) & 0xffffffff
        if op == "LOP3.LUT":
            assert a[5] in ("!PT", "!UPT"), a
            return lop3(int(a[4], 16), val(a[1], g), val(a[2], g), val(a[3], g))
        if op == "IADD3":
            assert a[1:3] in (["PT", "PT"], ["UPT", "UPT"]), a
            return (val(a[3], g) + val(a[4], g) + val(a[5], g)) & 0xffffffff
        if op == "SHF.R.U32.HI":                        # the high word of (b:a) >> s
            return val(a[3], g) >> val(a[2], g)
        if op == "SHF.R.S32.HI":
            v = val(a[3], g)
            return ((v - (1 << 32) if v & 0x80000000 else v) >> val(a[2], g)) & 0xffffffff
        return None

    for r in rows:
        guard, text = (r.sass[1:].split(None, 1) if r.sass.startswith("@") else (None, r.sass))
        op, args = text.split(None, 1)
        a = [x.strip() for x in args.split(",")]
        if op.startswith("U") or op == "VOTEU.ANY":    # uniform: once for the warp
            if guard is not None and not holds(guard, None):
                continue
            if op == "VOTEU.ANY":                       # the lanes running the row that hold the guard
                assert a[1] == "UPT", r.sass
                ur[a[0]] = ballot(a[2])
                continue
            v = alu(op[1:], a, None)
            assert v is not None, r.sass
            ur[a[0]] = v
            continue
        assert guard is None, r.sass
        if op == "VOTE.ANY":                            # every lane running the row gets the ballot
            assert a[1] == "PT", r.sass
            mask = ballot(a[2])
            for n in on:
                regs_of[n][a[0]] = mask
            continue
        for n in on:
            g = regs_of[n]
            v = alu(op, a, g)
            if v is not None:
                g[a[0]] = v
            elif op == "P2R":                           # P0 alone, the only form the copy saves
                assert a[1:] == ["PR", "RZ", "0x1"], r.sass
                g[a[0]] = int(g["P0"])
            elif op == "R2P":
                assert a[0] == "PR" and a[2] == "0x1", r.sass
                g["P0"] = bool(g[a[1]] & 1)
            elif op == "PLOP3.LUT":                     # PLOP3.LUT Pd, PT, Pa, Pb, Pc, lut, 0x0: bit 4a + 2b + c
                assert a[1] == "PT" and a[6] == "0x0", r.sass
                bit = 4 * holds(a[2], g) + 2 * holds(a[3], g) + holds(a[4], g)
                g[a[0]] = bool(int(a[5], 16) >> bit & 1)
            elif op == "STG.E.128":
                m = re.fullmatch(r"\[(R\d+)\.64(?:\+(0x[0-9a-f]+))?\]", a[0])
                assert m, r.sass
                src = int(a[1][1:])
                lo = int(m.group(1)[1:])
                addr = (g[f"R{lo}"] | g[f"R{lo + 1}"] << 32) + int(m.group(2) or "0x0", 16)
                stores.append((n, addr, tuple(g[f"R{src + k}"] for k in range(4))))
            else:
                raise AssertionError(r.sass)
