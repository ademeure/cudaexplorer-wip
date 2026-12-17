"""Old vs new assembler replies: asm_compare.py OLD.jsonl NEW.jsonl [OLD2 NEW2 ...]

Each pair is two asm_time.py outputs over the same word list. Per pair:
texts; old answers and old timeouts; of the old answers, how many new
replies are the same full JSON (word, variant, text, refusal reasons) and
how many differ; of the old timeouts, how many the new binary assembles,
refuses or still times out; the new per-text CPU and wall maxima; total CPU
old and new. Exit 1 on any different reply, any new timeout, or a refusal of
a text the old binary never answered. A file whose rows are not i = 0..n-1
in order (a lost or edited row) is refused. sass-isa/docs/stall-tools.md
shows a run.

--identity: also exit 1 on an old timeout, a text whose replies could not
be compared (an identity claim counts compared texts only). When both runs
used asm_time.py --exclude-first, the second-candidate replies ("r2") are
compared the same way; a pair where only one run has them is refused.
"""
import json
import sys


def load(path):
    return [json.loads(line) for line in open(path)]


def canon(reply):
    """A reply as canonical JSON text: Python's `==` would call `true` and
    `1`, or `1` and `1.0`, the same reply."""
    return json.dumps(reply, sort_keys=True)


def main(argv):
    identity = "--identity" in argv[1:]
    pairs = [x for x in argv[1:] if x != "--identity"]
    if not pairs or len(pairs) % 2:
        sys.exit(__doc__)
    bad = 0
    for of, nf in zip(pairs[::2], pairs[1::2]):
        old, new = load(of), load(nf)
        # asm_time.py writes one line per input text, in order: a file whose
        # indices have a gap lost a row, and a gap both files share would
        # still pass the word-list check below
        for f, rows in ((of, old), (nf, new)):
            if [r.get("i") for r in rows] != list(range(len(rows))):
                sys.exit(f"{f}: its row indices are not rows 0..{len(rows) - 1} in order "
                         f"(a row is missing or the file was edited)")
        if [(o["w"], o["t"]) for o in old] != [(n["w"], n["t"]) for n in new]:
            sys.exit(f"{of} and {nf} are not over the same word list")
        second = {"r2" in o for o in old} | {"r2" in n for n in new}
        if len(second) > 1:
            sys.exit(f"{of} and {nf}: only one of them ran --exclude-first")
        same = diff = old_to = now_ok = now_ref = new_to = 0
        diffs = []
        for o, n in zip(old, new):
            new_to += n["r"] is None
            if o["r"] is None:
                old_to += 1
                if n["r"] is not None:
                    now_ok += bool(n["r"].get("ok"))
                    now_ref += not n["r"].get("ok")
            elif canon(o["r"]) == canon(n["r"]):
                same += 1
            else:
                diff += 1
                diffs.append((o["t"], o["r"], n["r"]))
        print(f"{nf}: {len(new)} texts | old answered {len(old) - old_to}, timed out {old_to} | "
              f"identical {same}, DIFFERENT {diff} | old timeouts now ok {now_ok}, refused {now_ref} | "
              f"new timeouts {new_to} | new max {max(n['c'] for n in new):.2f} s cpu / "
              f"{max(n['s'] for n in new):.2f} s wall per text | total cpu old "
              f"{sum(o['c'] for o in old):.1f} s new {sum(n['c'] for n in new):.1f} s")
        if second == {True}:
            s2 = d2 = o2 = n2 = none2 = 0
            for o, n in zip(old, new):
                if o["r"] is None or n["r"] is None:
                    continue              # the first replies are counted above
                o_req, n_req = o.get("s2") is not None, n.get("s2") is not None
                if not o_req and not n_req:
                    none2 += 1            # no candidate to exclude (a refusal)
                elif o_req and o["r2"] is None:
                    o2 += 1               # old second request timed out
                elif n_req and n["r2"] is None:
                    n2 += 1
                elif o_req == n_req and canon(o["r2"]) == canon(n["r2"]):
                    s2 += 1
                else:
                    d2 += 1
                    diffs.append((o["t"] + "  [exclude-first]", o.get("r2"), n.get("r2")))
            print(f"   second candidate: identical {s2}, DIFFERENT {d2}, old timeouts {o2}, "
                  f"new timeouts {n2}, no second request {none2}")
            diff += d2
            new_to += n2
            old_to += o2
        for t, a, b in diffs[:5]:
            print(f"   DIFF {t}\n     old {json.dumps(a)[:400]}\n     new {json.dumps(b)[:400]}")
        bad += diff + new_to + now_ref + (old_to if identity else 0)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv)
