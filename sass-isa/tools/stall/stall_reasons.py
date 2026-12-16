"""The reasons ledger: why each stall field holds its value (STALL_REASONS=1)."""

import itertools


class ReasonRecord:
    """One constraint on one instruction's stall field.

    kind: PROPOSE (a base candidate), RAISE (a raise-only floor, lift or law; ``applied``
    False when a higher peer dominated it), LOWER (placement), CAP (yield cap, encoding
    clamp) or ABSORB (a slot absorbing part of a cumulative-window deficit; ``cause['add']``
    is what this window added).  ``value`` is the stall the constraint requires.
    """

    __slots__ = ("layer", "kind", "value", "applied", "cause", "note")

    def __init__(self, layer, kind, value, applied, cause, note):
        self.layer = layer
        self.kind = kind
        self.value = value
        self.applied = applied
        self.cause = cause
        self.note = note

    def as_dict(self):
        d = {"layer": self.layer, "kind": self.kind,
             "value": self.value, "applied": self.applied}
        if self.cause:
            d["cause"] = self.cause
        if self.note:
            d["note"] = self.note
        return d

    def __repr__(self):
        flag = "*" if self.applied else " "
        return "<%s%s %s=%d %s>" % (flag, self.kind, self.layer,
                                    self.value, self.note)


_REASON_FILL_SEQ = itertools.count(1)

#: _quantile_lift's tiers in words (10-15 are the sparse fallbacks of 0-5)
_LIFT_TIERS = {0: "exact-context match in the corpus", 1: "exact-context match in the corpus",
               2: "context match (opcode + neighbours)", 3: "context match (opcode + neighbours)",
               4: "opcode + nearby neighbours, pooled", 5: "opcode class, coarse",
               **dict.fromkeys(range(10, 16), "sparse-context fallback"),
               16: "default +2 cy margin (no corpus evidence for this context)",
               17: "context-floor table"}

#: a dependency record's label by its kind; any other kind "depends on" its producer
_DEP_LABELS = {"RAW": "{reg}: wait {lat} cy for {ref}'s result (read-after-write)",
               "WAR": "{reg}: {ref} must read it before this overwrites (write-after-read)",
               "WAW": "{reg}: ordered after {ref}'s write (write-after-write)",
               "GUARD": "predicate {reg}: wait {lat} cy for {ref} (guard)"}


class ReasonLog:
    """Per-kernel constraint ledger: ``stall[i]`` lists instruction i's ReasonRecords."""

    __slots__ = ("n", "stall", "yld", "bar", "seq")

    def __init__(self, n=0):
        self.seq = 0  # the fill pass that last reset it (call_policy publishes the newest)
        self._clear(n)

    def _clear(self, n):
        self.n = n
        self.stall, self.yld, self.bar = ([[] for _ in range(n)] for _ in range(3))

    def reset(self, n):
        self.seq = next(_REASON_FILL_SEQ)
        self._clear(n)

    def _reset_field(self, name, n):
        """Clear one ledger so the last pass of each field wins; a size change resets all."""
        if self.n != n:
            self.reset(n)
        else:
            self.seq = next(_REASON_FILL_SEQ)
            setattr(self, name, [[] for _ in range(n)])

    def reset_bar(self, n):
        self._reset_field("bar", n)

    def badd(self, i, layer, value, cause=None, note=""):
        """Record one barrier action (set or wait) of instruction i at scoreboard ``value``."""
        if 0 <= i < len(self.bar):
            self.bar[i].append(
                ReasonRecord(layer, "SET", int(value), True, cause, note))

    def reset_stall(self, n):
        self._reset_field("stall", n)

    def reset_yld(self, n):
        self._reset_field("yld", n)

    def snapshot(self):
        """A frozen copy; reset() replaces the field lists, so copying the outer lists suffices."""
        s = ReasonLog(0)
        s.n = self.n
        s.stall, s.yld, s.bar = ([list(x) for x in f] for f in (self.stall, self.yld, self.bar))
        return s

    def add(self, i, layer, value, kind="RAISE", applied=True,
            cause=None, note=""):
        self.stall[i].append(
            ReasonRecord(layer, kind, int(value), bool(applied), cause, note))

    def yadd(self, i, layer, value, kind="SET", cause=None, note=""):
        if 0 <= i < len(self.yld):
            self.yld[i].append(
                ReasonRecord(layer, kind, int(value), True, cause, note))

    @staticmethod
    def _lb(recs):
        """The records that bound the stall from below (pair_stall reads them too)."""
        return [r for r in recs if r.kind in _LB_KINDS]

    def sorted(self, i):
        return sorted(self.stall[i], key=lambda r: (-r.value, r.layer))

    def coheld(self, i):
        """(records tied at the binding value, value): relaxing any one alone changes nothing."""
        recs = self._lb(self.stall[i])
        if not recs:
            return [], 0
        mx = max(r.value for r in recs)
        return [r for r in recs if r.value == mx], mx

    def relax_all_binding(self, i):
        """stall[i]'s lower bound with every co-binding constraint relaxed at once."""
        held, mx = self.coheld(i)
        layers = {r.layer for r in held}
        rest = [r for r in self._lb(self.stall[i]) if r.layer not in layers]
        return max((r.value for r in rest), default=0)

    @staticmethod
    def _t2i(stalls):
        """time -> instruction index from the stalls; the last writer wins ties."""
        t2i, t = {}, 0
        for k, s in enumerate(stalls):
            t2i[t] = k
            t += s
        return t2i

    @staticmethod
    def _prod_ref(c, t2i):
        pi = c.get("prod_i")
        if pi is None and t2i:
            pi = t2i.get(c.get("prod_t"))
        return ("#%d %s" % (pi, c.get("prod", ""))).strip() if pi is not None \
            else c.get("prod", "?")

    @staticmethod
    def _lift_tier(t):
        return _LIFT_TIERS.get(t, "learned from the corpus")

    @staticmethod
    def label(r, t2i=None):
        """A plain-English 'the stall must be at least this because ...' for one record."""
        c = r.cause or {}
        if r.layer.startswith("dep:"):
            ref = ReasonLog._prod_ref(c, t2i)
            return _DEP_LABELS.get(c.get("dep"), "{reg}: depends on {ref}").format(
                reg=c.get("reg", "?"), lat=c.get("lat", "?"), ref=ref)
        if r.layer.startswith("floor:"):
            reg, dk = c.get("reg", "?"), c.get("dep", "")
            pr, cr = c.get("prod"), c.get("cons")
            proot, croot = c.get("prod_root", "?"), c.get("cons_root", "?")
            floor, src = c.get("floor", "?"), c.get("src")
            # law:guard, law:guard-ruled and law:guard-silicon state one hardware rule
            guard = ("guard law: a predicate written by %s is read by a guarded %s no "
                     "sooner than %s cycles later" % (proot, croot, floor))
            srcd = {
                "mined": "directly measured from NVIDIA's own code",
                "strict": "directly measured from NVIDIA's own code",
                "reference": "from the reference kernel's own spacing",
                "prod_lat": "%s's measured result latency" % proot,
                "silicon:measured": "checked silicon dependency boundary",
                "silicon:MOV-proxy": "MOV-derived LOP3 dependency estimate",
                "silicon:lowered": "NVIDIA's clean-window minimum for this "
                                   "exact pair, confirmed on silicon",
                "silicon:confirmed-fall": "the least spacing a GPU run confirmed "
                                          "for this exact read at this operand",
                "silicon:held-before-fall": "the spacing this pair needed before a "
                                            "GPU run lowered it for one other read; "
                                            "no run tested this read lower",
                "silicon:war": "measured silicon law: %s collects this "
                               "source late, and a sooner overwrite "
                               "corrupts it" % proot,
                "silicon:waw": "measured silicon law: %s writes late, on "
                               "top of a sooner overwrite" % proot,
                "rootmax": "conservative cap (widest %s->%s spacing ever seen)"
                           % (proot, croot),
                "classmax": "conservative cap (widest spacing seen for %s's "
                            "class)" % proot,
                "cap": "COARSE conservative cap — %s->%s spacing was never "
                       "directly measured, so this is a safe over-estimate"
                       % (proot, croot),
                "calib": "NVIDIA-calibrated value",
                # each law: label in plain words about the hardware rule, never
                # the project's own names for it
                "law:bankread": "an R2P / UR2UP reads its whole predicate "
                                "bank, and a predicate write that lands "
                                "after that read is lost (measured for some "
                                "writers on B300; every other writer and GPU "
                                "takes B300's largest value)",
                "law:dmma_dop": "a fixed-latency fp64 result read by a DMMA "
                                "operand: 8 to an ordinary reader plus the "
                                "DMMA's early A read (inferred)",
                "law:guard": guard,
                "law:guard-ruled": guard,
                "law:guard-silicon": guard,
                "law:timing": "when %s writes this register and when %s "
                              "reads it set this minimum; where that timing "
                              "is inferred, NVIDIA's own spacing for such "
                              "reads may lower it" % (proot, croot),
                "law:acc_contract": "an MMA that accumulates onto the previous "
                                    "%s's result waits the spacing NVIDIA's "
                                    "compiler gives that chain" % proot,
                "law:dsetp_pred": "a DSETP's predicate is not covered by its "
                                  "write scoreboard, so %s waits NVIDIA's "
                                  "minimum spacing for it" % croot,
                "law:dop_raw": "an fp64 %s result is not covered by its write "
                               "scoreboard, so %s waits NVIDIA's minimum "
                               "spacing for it" % (proot, croot),
                "law:imma_raw": "an IMMA releases its write scoreboard when it "
                                "issues, so %s waits NVIDIA's minimum spacing "
                                "for its result (inferred)" % croot,
                "law:urtc": "a uniform register written by %s is read by %s "
                            "no sooner than NVIDIA's minimum for that reader"
                            % (proot, croot),
                "law:urfar": "a uniform register written by %s and read on "
                             "%s's pipe, away from the register-file pipes, "
                             "takes NVIDIA's longer minimum" % (proot, croot),
                "legacy": "mined floor",
            }.get(src, "mined floor")
            out = ("%s spacing floor on %s: #%s %s -> #%s %s must be >= %s cy "
                   "apart (%s)" % (dk, reg, pr, proot, cr, croot, floor, srcd))
            if pr is not None and cr == pr + 1 and isinstance(floor, int) \
                    and floor > r.value:
                out += (" -- but the stall field maxes at %d, so it falls %d cy "
                        "short of this floor" % (r.value, floor - r.value))
            return out
        if r.layer == "lift":
            return ("NVIDIA emits >=%d cy for %s in this context (%s)"
                    % (r.value, c.get("root", "?"),
                       ReasonLog._lift_tier(c.get("tier"))))
        if r.layer == "issue":
            pipe = (c.get("pipe") or "?").replace("pipe_", "")
            return ("%s pipe can't issue the next op for %d cy (%s back-to-back "
                    "throughput)" % (pipe, r.value, c.get("root", "?")))
        if r.layer == "convention":
            if c.get("kind") == "pre-issue":
                return ("pre-issue throttle / pipe-port hazard before %s "
                        "(not yet itemised)" % c.get("root", "?"))
            return ("structural convention: pipeline drain / throttle / sync "
                    "(not yet itemised)")
        return r.note or r.layer

    @staticmethod
    def _short(r):
        c = r.cause or {}
        if r.layer.startswith("dep:"):
            return "%s (%s)" % (c.get("reg", "?"), (c.get("dep") or "").lower())
        return r.layer

    def render(self, i, text=None, stall=None, t2i=None):
        """Plain-English explanation of one stall: what forces it, what it would drop to
        without those, then the non-limiting requirements."""
        held, mx = self.coheld(i)
        heldset = {id(r) for r in held}
        s = mx if stall is None else stall
        head = "#%-3d stall=%-2d" % (i, s)
        if text:
            head += "  %s" % text.strip().rstrip(";").strip()
        if not self.stall[i]:
            return head + "\n   (structural / no recorded requirements)"
        lines = [head]
        nxt = self.relax_all_binding(i)
        if stall is not None and mx > s:
            lines.append("   wants %d but the stall field caps at %d (%d cy "
                         "short) — held by:" % (mx, s, mx - s))
        elif len(held) <= 1:
            lines.append("   forced to %d by 1 requirement "
                         "(remove it and the stall would be %d):" % (mx, nxt))
        else:
            lines.append("   forced to %d by %d requirements at once — lowering "
                         "any one alone changes nothing; clear them all and the "
                         "stall would be %d:" % (mx, len(held), nxt))
        lines += ["       - %s" % self.label(r, t2i) for r in held]
        others = [r for r in self.sorted(i) if id(r) not in heldset]
        pos = [r for r in others if r.value > 0]
        zero = [r for r in others if r.value == 0]
        if pos:
            lines.append("   also required, but below the stall (not the limit):")
            lines += ["       - needs >=%-2d  %s" % (r.value, self.label(r, t2i)) for r in pos]
        if zero:
            lines.append("   present but already satisfied (no wait): %s"
                         % ", ".join(self._short(r) for r in zero))
        return "\n".join(lines)

    def yreason(self, i):
        return self.yld[i][-1] if (i < len(self.yld) and self.yld[i]) else None

    def reconcile_to(self, stalls, ylds):
        """Make the ledger explain the final stalls: post-solve passes (S7 padding, the
        coverage fixed point) may move a stall after the ledger was built.  A raise gets a
        catch-up record, a lowering supersedes higher bounds; the encoding-cap shortfall stays."""
        for i in range(min(self.n, len(stalls))):
            st = stalls[i]
            cap = 11 if ylds[i] else 15
            lb = [r for r in self.stall[i] if r.kind in _LB_KINDS]
            cur = max((r.value for r in lb), default=0)
            if st > cur:
                self.add(i, "post-pass", st, kind="RAISE",
                         note="raised to %d by a post-solve pass (barrier S7 "
                              "stall padding / coverage fixed point)" % st)
            elif st < cur and st != cap:
                for r in lb:
                    if r.value > st:
                        r.value = st

    def render_all(self, texts, stalls):
        t2i = self._t2i(stalls)
        blocks = []
        for i in range(self.n):
            b = self.render(i, texts[i], stalls[i], t2i)
            yr = self.yreason(i)
            if yr is not None:
                b += "\n   yield=%d: %s" % (yr.value, yr.note)
            for br in (self.bar[i] if i < len(self.bar) else ()):
                b += "\n   %s" % br.note
            blocks.append(b)
        return "\n".join(blocks)

    def to_json(self, texts=None, stalls=None):
        t2i = self._t2i(stalls) if stalls is not None else None
        out = []
        for i in range(self.n):
            held, mx = self.coheld(i)
            yr = self.yreason(i)
            out.append({
                "i": i,
                "text": texts[i].strip() if texts else None,
                "stall": (stalls[i] if stalls is not None else mx),
                "binding_value": mx,
                "binding": [r.layer for r in held],
                "relax_all_binding_to": self.relax_all_binding(i),
                "constraints": [
                    {**r.as_dict(), "label": self.label(r, t2i)}
                    for r in self.sorted(i)],
                "yield": (yr.value if yr else None),
                "yield_reason": (yr.note if yr else None),
                "yield_rule": (yr.layer if yr else None),
                "barriers": [
                    {"action": br.layer, "index": br.value, "note": br.note}
                    for br in (self.bar[i] if i < len(self.bar) else ())],
            })
        return out


_LB_KINDS = ("PROPOSE", "RAISE", "ABSORB")
