"""The proof load for serve scheduling: a recorded mix of agents' and a person's ops, replayed in scaled
time against a real serve whose worker ops are fake, so a scheduling change is measured against the
same draws.

    python3 scripts/serve_mix.py derive SAMPLES.jsonl ... --out MIX.json [--since T] [--until T]
                                 [--skip-kernels a,b] [--replay REPLAY.jsonl]
    python3 scripts/serve_mix.py run [--mix MIX.json] [--seed 1] [--scale 50] [--mix-s 3600]
                                 [--persons 30] [--no-person-slots] [--json OUT.json]

``derive`` reads serve_watch.py samples of a live serve and writes the mix: every agent op that held a
slot as (op, hold s, GPU wait s), the agents' think times (the gap from one op's end to the next op on
the same kernel, 0 to 300 s), the number of agent streams (the mean count of agent requests in flight),
and the person's ops and think times likewise. A page replay's file (serve_page_replay.py) adds the
person's short reads, which 2 s samples cannot see, as their worker block.

``run`` starts a serve in this process behind a gateway key, as the release runs one, with every
``sassrun`` swapped for a fake op that holds its worker as a recorded op held its slot (scaled down by
``--scale``) and signals a KernelBox batch for its GPU wait. Each agent stream works on its own kernel
and loops: think, then one op drawn from the mix, unsigned from loopback like the live agents. The
person loops the same way on a kernel of their own, signed by the gateway key. Every draw comes from a
generator seeded by ``--seed`` and the stream, so every run of one seed makes the same draws.
``--persons`` (30 by default, for the dozens of people a release serves) runs that many signed persons
at once, each on a kernel of their own with the person's ops and think times. Every lane's worker starts
before the clock does, and a lane the serve leaves cold stops the run, because a cold start is not
scaled and would count fifty-fold against the first op's wait.
It prints the share of time agents held every shared slot, the person's slot wait and start delay, and
per op kind the slot wait and hold, CPU seconds, GPU wait and peak MiB the serve recorded for each op
(dispatch.py's op record, read back from the stage ledger). Waits and holds are in mix seconds (the
real time times ``--scale``), except the person's slot wait and start delay, which are real ms,
because a slot kept for people is taken at the serve's own speed.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import hmac
import json
import os
import random
import secrets
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from serve_watch import attribute, load, pct, spread, when  # noqa: E402

MIX = os.path.join(HERE, "serve_mix.json")
SCHEMA = "kernelscope/serve-mix@1"
PERSON = "alice"
REPLAY_READS = ("plan", "launch_spec", "readback_preview", "sass_dump")


def derive(samples, skip=frozenset(), replay=None, replay_since=None, replay_until=None) -> dict:
    rows, series = attribute(samples, skip)
    ran = [r for r in rows if r["slot_hold_s"] is not None]

    def ops(kind):
        return [[r["op"], r["slot_hold_s"], r["stages"].get("gpu_wait", 0.0)] for r in ran
                if r["kind"] == kind]

    def thinks(kind, cap):
        gaps, by = [], defaultdict(list)
        for r in sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["t0"]):
            by[r["name"] if kind != "human" else r["actor"]].append(r)
        for rs in by.values():
            gaps += [min(cap, max(0.0, round(b["t0"] - a["t0"] - a["wall_s"], 2)))
                     for a, b in zip(rs, rs[1:])]
        return gaps

    agents = [r for r in rows if r["kind"] in ("unknown", "other")]
    in_flight = [sum(1 for r in agents if r["t0"] <= s["t"] < r["t0"] + r["wall_s"]) for s in series]
    person = ops("human")
    for line in open(replay) if replay else ():
        r = json.loads(line)
        h = r.get("host") or {}
        if (r.get("req") in REPLAY_READS and "dispatch_ms" in h
                and (not replay_since or r["t"] >= replay_since)
                and (not replay_until or r["t"] < replay_until)):
            person.append([r["req"], round((r.get("worker_total_ms", 0) + h["dispatch_ms"]) / 1000, 3), 0.0])
    return {"schema": SCHEMA,
            "source": {"samples": len(samples), "from_t": samples[0]["t"], "to_t": samples[-1]["t"]},
            "agents": {"streams": max(1, round(sum(in_flight) / max(1, len(in_flight)))),
                       "think_s": thinks("unknown", 300.0), "ops": ops("unknown") + ops("other")},
            "person": {"think_s": thinks("human", 120.0) or [5.0], "ops": person}}


def fake_op(cfg, body):
    """Stands in for ``sassrun`` in a lane worker: holds the worker ``hold`` real seconds, the last
    ``gpu`` of them inside a KernelBox batch's signals, burns ``cpu`` CPU seconds, touches ``mb`` MiB
    and runs a child that touches ``child`` MiB first. The function names them as
    ``kind~hold~gpu[~cpu~mb~child]``."""
    import subprocess
    from lineinfo_split import stages
    kind, *nums = str(body.get("function")).split("~")
    hold, gpu, cpu, mb, child = (list(map(float, nums)) + [0.0] * 5)[:5]
    with stages.span(kind):
        if child:
            subprocess.run([sys.executable, "-c", f"b = b'1' * ({int(child)} << 20)"], check=True)
        buf = b"\1" * (int(mb) << 20)
        t = time.process_time()
        while time.process_time() - t < cpu:
            pass
        del buf
        time.sleep(max(0.0, hold - gpu - cpu))
        if gpu > 0:
            sid, tag = "mix-" + uuid.uuid4().hex[:8], stages.current_tag()
            stages.signal("batch", {"submission_id": sid, "state": "queued"}, tag=tag)
            time.sleep(gpu)
            stages.signal("batch", {"submission_id": sid, "state": "finished", "terminal": True}, tag=tag)
    return 200, {"ok": True, "stage": "done"}


def install(srv) -> None:
    """Swap ``srv``'s sassrun for fake_op; every other op stays real."""
    real = srv.op_fn
    srv.op_fn = lambda name: fake_op if name == "sassrun" else real(name)


def signed(user: str) -> dict:
    """A gateway's signature of ``user`` under KSCOPE_ACTOR_KEY (serve/principal.py:resolve_actor)."""
    ts = str(int(time.time()))
    sig = hmac.new(os.environ["KSCOPE_ACTOR_KEY"].encode(), f"{ts}\n{user}".encode(),
                   hashlib.sha256).hexdigest()
    return {"X-KScope-Actor": user, "X-KScope-Actor-Ts": ts, "X-KScope-Actor-Sig": sig}


def post(base, name, function, headers) -> tuple:
    """-> (code, payload). The timeout is far above the mix's longest hold (781 s), and a request that
    gets no answer comes back as code 0 with its exception's name as the stage, so it counts as lost
    instead of killing its stream. An error whose body is not JSON (send_error's HTML) keeps its code."""
    req = urllib.request.Request(base + "/api/sassrun", data=json.dumps(
        {"name": name, "function": function}).encode(), headers={"Content-Type": "application/json",
                                                                  **headers})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:                          # an HTML body, or a body that never came
            return e.code, {"stage": "not json"}
    except Exception as e:
        return 0, {"stage": type(e).__name__}


def run_mix(srv, base, mix, *, seed=1, scale=50.0, mix_s=3600.0, persons=1) -> dict:
    """Replay ``mix`` against ``srv`` (install() done) for ``mix_s`` mix seconds, then let the ops in
    flight finish -> the summary main() prints."""
    agents = mix["agents"]["streams"]
    with urllib.request.urlopen(base + "/api/status", timeout=60) as r:
        shared = json.load(r)["lanes"]["max_parallel_ops"]
    # each person on a kernel of their own (``person``, then ``person1``...), signed as a person of their own
    people = [("person" if i == 0 else f"person{i}", PERSON if i == 0 else f"{PERSON}{i}")
              for i in range(persons)]
    warm(srv, base, [(f"agent{i}", dict) for i in range(agents)] + [(k, lambda u=u: signed(u)) for k, u in people])
    srv.lock_wait = 60.0 / scale                  # the UI's 60 s wait for a lane and a slot
    recs, lock = [], threading.Lock()
    t0 = time.monotonic()
    end = t0 + mix_s / scale

    def stream(who, name, part, headers):
        rng = random.Random(f"{seed}:{who}")
        while True:
            think = rng.choice(part["think_s"]) / scale
            kind, hold, gpu = rng.choice(part["ops"])
            if time.monotonic() + think >= end:
                return
            time.sleep(think)
            sent = time.monotonic()
            code, p = post(base, name, f"{kind}~{hold / scale:.4f}~{gpu / scale:.4f}", headers())
            host = (p.get("timings") or {}).get("host") or {}
            with lock:
                recs.append({"who": who, "kind": kind, "code": code, "at": sent - t0,
                             "done": time.monotonic() - t0, "slot_at_ms": slot_at_ms(host),
                             "cap_ms": host.get("queue_capacity_ms", 0),
                             "stage": p.get("stage") if code != 200 else None})
    together([(stream, (f"agent{i}", f"agent{i}", mix["agents"], dict)) for i in range(agents)]
             + [(stream, (k, k, mix["person"], lambda u=u: signed(u))) for k, u in people])
    kinds = {op[0] for part in (mix["agents"], mix["person"]) for op in part["ops"]}
    return summarise(srv, recs, kinds, scale, mix_s, real_s=time.monotonic() - t0, seed=seed,
                     full=agents_full(recs, shared, mix_s / scale), agents=agents, persons=len(people),
                     log=sorted(recs, key=lambda r: r["at"]))


def warm(srv, base, lanes) -> None:
    """Start every lane's worker before the clock starts, at the serve's own speed: a cold start is not
    scaled, so a lane left cold would charge its start, times the scale, to the first op's wait. A
    warm-up the serve refuses, or a lane whose worker is gone by the end (reaped to make room for a later
    lane's), stops the run rather than leave its lane cold."""
    srv.lock_wait = 540.0                         # far under post()'s timeout, so a long wait answers busy
    codes = {}

    def one(name, headers):
        codes[name] = post(base, name, "warmup~0", headers())[0]
    together([(one, lane) for lane in lanes])
    with srv._lanes_lock:
        live = {ln["key"] for ln in srv._lanes.values()      # as worker_pool's own live-lane list reads them
                if ln.get("worker") is not None and ln["worker"]["proc"].is_alive()}
    cold = sorted(n for n, _ in lanes if codes.get(n) != 200 or "artifact:" + n not in live)
    if cold:
        raise SystemExit(f"the warm-up left {len(cold)} of {len(lanes)} lanes ({', '.join(cold[:5])}) with no "
                         "live worker: the mix would start with cold workers")


def is_person(who: str) -> bool:
    """A person's stream or kernel (``person``, ``person1``...), as against an agent's (``agent0``...)."""
    return who.startswith("person")


def slot_at_ms(host: dict):
    """When a request took its slot, in ms from its first byte: the end of the serve's ``queue`` tile
    (dispatch.py:_attach_host_timings), which begins after accept and admit, as ``queue_ms`` does. None
    for a request that took no slot."""
    q = next((t for t in host.get("bar") or () if t.get("name") == "queue"), None)
    return q and q["at"] + q["ms"]


def agents_full(recs, shared: int, span: float) -> float:
    """The share of the first ``span`` real seconds in which agents' ops held at least ``shared``
    slots, each from its slot (its send plus its slot_at_ms) to its answer."""
    edges = sorted(e for r in recs if not is_person(r["who"]) and r["code"] == 200 and r["slot_at_ms"] is not None
                   for e in ((r["at"] + r["slot_at_ms"] / 1000, 1), (r["done"], -1)))
    full, held, last = 0.0, 0, 0.0
    for t, d in edges:
        t = min(t, span)
        full += (t - last) if held >= shared else 0.0
        held, last = held + d, t
    return full / span if span else 0.0


def together(calls) -> None:
    """Run each (function, args) in a thread of its own and wait for all of them."""
    threads = [threading.Thread(target=f, args=a) for f, a in calls]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def summarise(srv, recs, kinds, scale, mix_s, **head) -> dict:
    from lineinfo_split.serve.stage_ledger import load_stage_ledger
    usage = defaultdict(list)
    for row in load_stage_ledger(srv.workdir)["entries"]:
        # the fake op's span names its kind; a library step may add spans of its own
        kind = next((k for k in row.get("ms") or {} if k in kinds), None)
        if row.get("op") == "sassrun" and kind is not None and "usage" in row:
            who = "person" if is_person(str(row.get("name") or "")) else "agent"
            usage[(who, kind)].append(row["usage"])
    out = dict(head, scale=scale, mix_s=mix_s, requests=len(recs),
               busy=sum(1 for r in recs if r["code"] == 409),
               lost=sum(1 for r in recs if r["code"] not in (200, 409)))
    mine = [r for r in recs if is_person(r["who"]) and r["code"] == 200]
    out["person"] = {"n": len(mine),
                     "slot_wait_ms": [round(r["cap_ms"], 1) for r in mine],
                     "start_ms": [r["slot_at_ms"] for r in mine if r["slot_at_ms"] is not None],
                     "busy": sum(1 for r in recs if is_person(r["who"]) and r["code"] == 409)}
    out["kinds_cover"] = (sum(len(us) for us in usage.values()),
                          sum(1 for r in recs if r["code"] == 200))   # the ledger keeps its last 2,000 rows
    out["kinds"] = {}
    for (who, kind), us in sorted(usage.items()):
        def col(k, f=1.0):
            return [float(u.get(k) or 0) * f for u in us]
        out["kinds"][f"{who}|{kind}"] = {
            "n": len(us), "slot_wait_s": col("slot_wait_ms", scale / 1000),
            "slot_hold_s": col("slot_hold_ms", scale / 1000), "cpu_s": col("cpu_s"),
            "gpu_wait_s": col("gpu_wait_s", scale), "peak_mb": col("peak_mb"), "spawns": col("spawns")}
    return out


def show(s: dict) -> None:
    def p2(xs, fmt="%.1f"):
        return "-" if not xs else f"{fmt % pct(xs, .5)}/{fmt % pct(xs, .95)}"
    print(f"mix: seed {s['seed']}, {s['mix_s']:.0f} mix s at scale {s['scale']:g} in {s['real_s']:.1f} real s, "
          f"{s['agents']} agent streams, {s.get('persons', 1)} persons, {s['requests']} requests, "
          f"{s['busy']} busy 409s, {s['lost']} lost")
    for r in s["log"]:
        if r["code"] not in (200, 409):
            print(f"  lost: {r['who']} {r['kind']} sent at {r['at']:.1f} real s: {r['stage'] or 'no stage'}" + (f" (HTTP {r['code']})" if r["code"] else ""))
    print(f"agents held every shared slot {100 * s['full']:.0f} % of the time")
    p = s["person"]
    print(f"persons: {p['n']} ops, {p['busy']} busy; slot wait real ms p50/p95/max "
          f"{spread(p['slot_wait_ms'])}; start (first byte to slot) real ms {spread(p['start_ms'])}")
    have, ops = s.get("kinds_cover", (0, 0))
    print("who|kind: n; slot wait s; slot hold s; cpu s; gpu wait s; peak MiB (p50/p95); spawns"
          + (f" (the last {have} of {ops} ops: the stage ledger keeps its last 2,000 rows, warm-ups included)" if have < ops else ""))
    for k, d in s["kinds"].items():
        print(f"  {k}: {d['n']}; {p2(d['slot_wait_s'])}; {p2(d['slot_hold_s'])}; "
              f"{p2(d['cpu_s'], '%.3f')}; {p2(d['gpu_wait_s'])}; {p2(d['peak_mb'], '%.0f')}; "
              f"{sum(d['spawns']):.0f}")


@contextlib.contextmanager
def mix_serve(root: str):
    """A serve over a fresh data dir under ``root``, with fake_op installed and no access log."""
    from lineinfo_split import items
    from lineinfo_split.serve.startup import make_server
    data = os.path.join(root, "webui", "data")
    os.makedirs(data)
    items.ensure_layout(data)
    srv = make_server(host="127.0.0.1", port=0, webui_dir=os.path.dirname(data), data_dir=data,
                      workdir=os.path.join(root, "work"), lock_wait=60.0)
    loud = srv.RequestHandlerClass                # partial(LiveHandler, directory=...), startup.py
    srv.RequestHandlerClass = functools.partial(
        type("Quiet", (loud.func,), {"log_message": lambda self, fmt, *args: None}), *loud.args, **loud.keywords)
    install(srv)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive")
    d.add_argument("samples", nargs="+")
    d.add_argument("--out", required=True)
    d.add_argument("--since")
    d.add_argument("--until")
    d.add_argument("--skip-kernels")
    d.add_argument("--replay")
    r = sub.add_parser("run")
    r.add_argument("--mix", default=MIX)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--scale", type=float, default=50.0)
    r.add_argument("--mix-s", type=float, default=3600.0)
    r.add_argument("--no-person-slots", action="store_true", help="KSCOPE_PERSON_OPS=0: the serve "
                   "before person slots, for the same draws")
    r.add_argument("--json")
    r.add_argument("--persons", type=int, default=30, help="signed persons at once, each on a kernel of "
                   "their own, with the mix's person stream (default 30: a release serves dozens)")
    args = ap.parse_args(argv)
    if args.cmd == "derive":
        since, until = args.since and when(args.since), args.until and when(args.until)
        mix = derive(load(args.samples, since, until),
                     frozenset(k for k in (args.skip_kernels or "").split(",") if k),
                     args.replay, since, until)
        with open(args.out, "w") as f:
            json.dump(mix, f, indent=None, separators=(",", ":"))
            f.write("\n")
        print(f"{len(mix['agents']['ops'])} agent ops, {mix['agents']['streams']} streams, "
              f"{len(mix['person']['ops'])} person ops -> {args.out}")
        return 0
    with open(args.mix) as f:
        mix = json.load(f)
    if mix.get("schema") != SCHEMA:
        raise SystemExit(f"{args.mix} is not a {SCHEMA} mix")
    # the release's gateway signs people with a key; this serve's own, never shown
    os.environ.setdefault("KSCOPE_ACTOR_KEY", secrets.token_hex(16))
    if args.no_person_slots:
        os.environ["KSCOPE_PERSON_OPS"] = "0"
    lanes = mix["agents"]["streams"] + max(1, args.persons)
    preset = os.environ.get("KSCOPE_MAX_WORKERS")
    if preset is not None and not preset.isdigit():
        raise SystemExit(f"KSCOPE_MAX_WORKERS={preset!r} is not a count: unset it or give a whole number")
    if preset is not None and int(preset) < lanes:
        raise SystemExit(f"KSCOPE_MAX_WORKERS={preset} is below the mix's {lanes} lanes, so the warm-up would "
                         "reap a warm worker: unset it or raise it")
    if lanes > 8:                                  # a warm worker per lane, past the default 8
        os.environ.setdefault("KSCOPE_MAX_WORKERS", str(lanes))
    with tempfile.TemporaryDirectory(prefix="serve-mix-") as root, mix_serve(root) as (srv, base):
        s = run_mix(srv, base, mix, seed=args.seed, scale=args.scale, mix_s=args.mix_s, persons=args.persons)
    show(s)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(s, f)
    return 1 if s["lost"] else 0


if __name__ == "__main__":
    import serve_mix                              # the named module, so a worker unpickles fake_op
    sys.exit(serve_mix.main())
