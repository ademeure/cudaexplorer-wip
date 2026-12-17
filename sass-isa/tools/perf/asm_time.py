"""Assembler timing harness: asm_time.py SASS SCHEMA WORDS OUT [--jobs N] [--timeout S]

Assembles every text of WORDS (a JSON list of [hexword, text], asm_words.py)
with `SASS serve --schema SCHEMA`, one server per shard (shard k takes every
N-th text), and writes OUT as JSON lines in input order: {"i", "w" (gold
hexword), "t" (text), "s" (wall seconds for this text), "c" (server CPU
seconds for it, from /proc/<pid>/stat, 10 ms resolution), "r" (the server's
full reply, or null when the text timed out)}. A text with no answer within
S seconds is recorded as timed out and its server is restarted after it.
Schema load is excluded: timing starts after the server answers a `caps`
probe. It runs on Linux only, because it reads the server's CPU time from
/proc. sass-isa/docs/stall-tools.md shows a run.

--exclude-first: after each answer that names its candidate ("cand"), ask
again with that candidate excluded, the request the oracle-retry loop sends
(sass_assemble: `exclude`), and record the second reply as "r2" (with "s2",
"c2"; null when it timed out). It covers the second-candidate search, which
a plain request never reaches.
"""
import argparse, json, os, select, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("bin"); ap.add_argument("schema"); ap.add_argument("texts"); ap.add_argument("out")
ap.add_argument("--jobs", type=int, default=2)
ap.add_argument("--timeout", type=float, default=30.0)
ap.add_argument("--load", type=float, default=600.0)
ap.add_argument("--exclude-first", action="store_true")
a = ap.parse_args()

items = json.load(open(a.texts))
res = [None] * len(items)
errs = []


TICK = os.sysconf("SC_CLK_TCK")


def cpu(pid):
    """utime+stime of pid in seconds (10 ms resolution)."""
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / TICK


def readline(p, buf, deadline):
    while True:
        nl = buf.find(b"\n")
        if nl >= 0:
            return buf[:nl], buf[nl + 1:]
        r = select.select([p.stdout], [], [], max(0.0, deadline - time.monotonic()))[0]
        if not r:
            return None, buf
        chunk = os.read(p.stdout.fileno(), 1 << 16)
        if not chunk:
            raise RuntimeError(f"server closed output (rc {p.wait()})")
        buf += chunk


def shard(k):
    idx = list(range(k, len(items), a.jobs))
    pos = 0
    try:
        while pos < len(idx):
            p = subprocess.Popen([a.bin, "serve", "--schema", a.schema],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            try:
                p.stdin.write(b'{"op":"caps"}\n'); p.stdin.flush()
                line, buf = readline(p, b"", time.monotonic() + a.load)
                if line is None:
                    raise RuntimeError("schema load timed out")
                while pos < len(idx):
                    i = idx[pos]
                    c0 = cpu(p.pid)
                    t0 = time.monotonic()
                    p.stdin.write((json.dumps({"op": "asm", "text": items[i][1]}) + "\n").encode())
                    p.stdin.flush()
                    line, buf = readline(p, buf, t0 + a.timeout)
                    dt = time.monotonic() - t0
                    dc = cpu(p.pid) - c0
                    pos += 1
                    if line is None:
                        res[i] = {"i": i, "w": items[i][0], "t": items[i][1], "s": round(dt, 4), "c": round(dc, 3), "r": None}
                        break                      # restart the server after it
                    res[i] = {"i": i, "w": items[i][0], "t": items[i][1], "s": round(dt, 4),
                              "c": round(dc, 3), "r": json.loads(line)}
                    if a.exclude_first:
                        cand = res[i]["r"].get("cand") if res[i]["r"].get("ok") else None
                        res[i]["r2"] = res[i]["s2"] = res[i]["c2"] = None
                        if cand:
                            c0, t0 = cpu(p.pid), time.monotonic()
                            p.stdin.write((json.dumps({"op": "asm", "text": items[i][1],
                                                       "exclude": [cand]}) + "\n").encode())
                            p.stdin.flush()
                            line, buf = readline(p, buf, t0 + a.timeout)
                            res[i]["s2"] = round(time.monotonic() - t0, 4)
                            res[i]["c2"] = round(cpu(p.pid) - c0, 3)
                            if line is None:
                                break              # r2 stays null; restart the server
                            res[i]["r2"] = json.loads(line)
            finally:
                if p.poll() is None:
                    p.kill()
                p.wait()
    except Exception as e:  # never let a dead server read as an answer
        errs.append(repr(e))


t0 = time.time()
ths = [threading.Thread(target=shard, args=(k,)) for k in range(min(a.jobs, len(items)) or 0)]
for t in ths:
    t.start()
for t in ths:
    t.join()
if errs:
    sys.exit(f"shard failed: {errs[0]}")
with open(a.out, "w") as f:
    for r in res:
        f.write(json.dumps(r, sort_keys=True) + "\n")
n_to = sum(1 for r in res if r["r"] is None)
n_ok = sum(1 for r in res if r["r"] and r["r"].get("ok"))
mx = max((r["s"] for r in res), default=0)
mc = max((r["c"] for r in res), default=0)
print(f"{a.texts}: {len(res)} texts, ok {n_ok}, refused {len(res) - n_ok - n_to}, timed out {n_to}, "
      f"max {mx:.3f} s wall / {mc:.2f} s cpu per text, total cpu {sum(r['c'] for r in res):.1f} s, wall {time.time() - t0:.1f} s -> {a.out}", flush=True)
