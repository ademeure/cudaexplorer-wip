# Measuring serve scheduling: the proof load

A change to how the serve schedules work (slots, lanes, fair turns, pools) is measured here against the
same arrivals before and after, and a live serve is watched without being loaded. The tools are in
`studio/kernelscope/scripts/`, and each one's `--help` and docstring give every option.

| Tool | What it does |
|---|---|
| `serve_watch.py sample` | appends GET /api/status every 2 s to a JSONL file: lanes, the GPU queue and the op log with each op's `usage` ([CONCURRENCY.md](CONCURRENCY.md#where-the-wall-went), "Where the wall went"). `--alert-wait S` exits 1 once a person has waited S seconds for a slot |
| `serve_watch.py report` | attributes each pending request's sampled time to its admission stages, and prints per op and actor kind the wall and stage times, slot occupancy, slot-seconds per op, and each op's usage |
| `serve_page_replay.py` | sends a page load's read-only requests one at a time and reports their lane wait, slot wait and work from the serve's own host timings |
| `serve_mix.py derive` | turns status samples (and optionally a page replay) into a mix file |
| `serve_mix.py run` | replays a mix in scaled time against a real serve in its own process whose `sassrun` is a fake op |

## The mix

`studio/kernelscope/scripts/serve_mix.json` was derived from a live shared serve's samples over half an hour in which
agents held all 3 shared slots in 88 % of the samples, plus a page replay of the same window for the
person's short reads. A mix is made like this:

```
python3 scripts/serve_mix.py derive status.jsonl --until <time> \
    --skip-kernels <smoke kernels> --replay replay.jsonl --out scripts/serve_mix.json
```

The shipped mix holds 73 agent ops that held a slot, each as (op, hold s, GPU wait s), among them 5
`inline_sass` ops of 80 to 781 s, 16 `recompile` ops of 8 to 200 s and 10 `sass_textedit` ops of 1 to
205 s. It also holds 85 agent think times (the gap from one op's end to the next op on the same kernel,
cut at 300 s), 5 agent streams (the mean count of agent requests in flight was 4.7), and 44 person ops:
the person's own slot holds that the samples saw (about 1 to 11 s, rounded up by the 2 s sampling) and
the replay's reads, whose worker block was 4 ms to 1.7 s under that load. No request waited on a GPU in
that window, so every GPU wait in the mix is 0. The samples hold no CPU or memory figures, so the fake op
uses neither.

## How `run` works

`run` starts a serve behind a gateway key, as a release runs one, and swaps `sassrun` for
`serve_mix.fake_op`, which holds its lane worker for the recorded hold divided by `--scale` (50 by
default). Five agent streams, unsigned from loopback like live agents, each loop on a kernel of their
own: think, then one op drawn from the mix. Each person loops the same way on a kernel of their own,
with requests that the gateway key signs as that person. Each stream draws from a generator seeded by
`--seed` and its name, so one seed gives the same op kinds, holds and think times in every run. Each
stream is a closed loop, so the send times still shift with how long each answer took, and the request
counts vary by a few between runs of one seed. The serve's lane wait is scaled too (60 s becomes 1.2 s
at scale 50), and the ops still running at the end finish before the summary.

The per-kind figures come from the usage records the serve wrote to its stage ledger, so the mix also
exercises those records end to end. The share of time agents held every shared slot is measured from
the agents' own requests, each from its slot to its answer as the client received it. A request's slot
time (`slot_at_ms`) is the end of the `queue` tile in the serve's host timings, in ms from the
request's first byte, so it includes the accept and admission that come before the serve's `queue_ms`
begins.

Waits and holds are in mix seconds, except a person's slot wait and start delay, which are real
milliseconds, because a slot kept for people is taken at the serve's own speed and is not scaled.

The fake ops use no CPU, GPU or memory of their own, so the per-kind CPU, GPU and memory columns
describe the lane workers, not the op kinds. A worker that ran the `ktime` warm-up stays resident at
several hundred MiB, and an op's peak can never be below its worker's size when it begins. So the mix
proves the usage records and the slot behaviour, and the real CPU, GPU and memory spread per op kind
has to come from live samples, which `serve_watch.py sample` records from the op log. Even then, `ktime`
and `sass_trace` are left out of those claims, because their helpers run outside the worker.

### Warm lanes before the clock

Each lane's worker starts before the clock does, and the serve waits for it at its own speed. A lane
the serve leaves cold stops the run, and so does a lane whose worker is gone once every lane has
warmed, because a later lane's warm-up reaped it. `run` raises `KSCOPE_MAX_WORKERS` to the lane count
when it is unset and refuses to run when it is set lower. Without this, a many-person run started with
most lanes cold, the first op on each cold lane paid an unscaled worker start inside its slot, and the
scale multiplied that fifty-fold into what looked like a one-minute person wait.

## What the measurements showed

With one person against five agent streams, the slots kept for people (`KSCOPE_PERSON_OPS`) did their
job. Agents held every shared slot 84 to 86 % of the time, close to the live window's 88 %, and the
person never waited for a slot. The person's slowest start, about 110 ms on a loaded box, was spent in
the gate and admission. With `--no-person-slots` (the same draws on a serve with
`KSCOPE_PERSON_OPS=0`), the person's slot wait reached 884 ms real at p95, which is 44 s in mix time.

A release serves dozens of people, so `run` runs 30 signed persons by default (`--persons`), and a run
with `--persons 1` is a smoke test, not the proof. With many persons the number of person slots
matters:

| Persons | Person slots | Agents on every shared slot | Person slot wait p50 / p95 / worst, real ms |
|---|---|---|---|
| 30 | 2 | 76 % | 21 / 177 / 552 |
| 30 | 6 | 86 % | 0 / 0 / 136 |
| 30 | 12 | 86 % | 0 / 0 / 0 |
| 50 | 2 | 15 % | 80 / 532 / 1,052 |
| 50 | 6 | 71 % | 30 / 141 / 532 |
| 50 | 12 | 85 % | 0 / 72 / 311 |

With 2 person slots, people wait for each other, and they also take the shared slots: a signed person
may take any free slot and goes before agents' waiters, so at 50 persons agents held every shared slot
only 15 % of the time, and 64 of their 147 requests were refused as busy. Person ops are short (0.3 s
at p50 in the mix), but each also pays a few real ms of serve work, which the scale multiplies too.

A scaled run and a real-length run do not match. Thirty persons with 2 person slots, over 10 mix
minutes with agents that never think, waited 19.7 s at p95 at scale 50 but only 2.4 s at scale 1 (every
op at its real length). At real length, though, agents never held every shared slot, because thirty
persons at their real pace kept taking the shared slots ahead of them. So read a scaled person wait as
an upper bound, not a prediction, and read the agents' share in the same run before you compare two
runs.

## How to rerun

From `studio/kernelscope/`, with no GPU and no scheduler bundle needed, in a Python environment that
has the studio's packages (the [README](../README.md) says which):

```
KBOX_MCP_OFFLINE=1 SASS_SCHED_DATA=$(mktemp -d) python3 scripts/serve_mix.py run --seed 1
```

Add `--persons N` for another count of persons, `--no-person-slots` to run the same draws on a serve
with `KSCOPE_PERSON_OPS=0`, `--mix-s` for a shorter mix, `--scale 1` for ops at their real length, and
`--json FILE` to keep the summary with every request's record (`log`: who, op kind, code, send and
answer times, slot time, slot wait). A request that gets no answer within 3,600 s (far above the mix's
longest hold, 781 s) is logged with code 0 and its exception's name as the stage. It counts as lost, as
does any answer other than 200 or 409, and a lost request makes the run exit 1. The per-kind table
covers at most the stage ledger's last 2,000 rows (warm-ups included), and says so when a run had more.

Samples merged from two different serves can share a `seq` and a time, so `report` reads one serve's
samples at a time. To watch a live serve read-only, sample it and report the window afterwards:

```
python3 scripts/serve_watch.py sample status.jsonl --duration 3600
python3 scripts/serve_watch.py report status.jsonl --since <ISO time>
```
