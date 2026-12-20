# 03 — Multi-Level Profiling, `ktime` & Debugging

## Level 0 — Free CPU Checks (Always Run First)
| Check | Exact Call | Key Signal |
|---|---|---|
| Build & apply patch | `propose_version {name, source, gpu_type}` | Note: `propose_version`'s census is the **pre-apply marker build** (`catalog_ops.py:857–865`)! Check full output for `local_mem: "none"` (brief omits it), then audit the applied patch below. |
| Applied-patch size, regs & opcodes | `sass_range {name, function, patch_id, opcodes: true}`, `sass_diagnose {name, function, patch_id}` | True applied `.text` (`insns * 16 B` vs target L1I), register count, top pipes, occupancy wall |
| Bindings & encoding | `inline_sass {name, function, dry_run: true}`, `sass_check {arch, text}` | `inline_sass` binds named VRs (`@VP_lane0`, `D_old.x`); `sass_check` checks **concrete listing rows (`R*`/`UR*`/`P*`, `<= 128` rows/call)** for **both `all_exact` and `all_safe`** |
| Live regs, BIF & spans | `sass_textedit {name, function, dump_only: true, columns: ["live", "bif"]}` | `dump_only: true` required; `0` stray `B*` in `LDG` bursts, `0` `.reuse`+`Y` |
| Static SM pipes & banks | `sass_pipe {blocks: "sass"}` then `{block_line, loop_iters: 4}`, `sass_banks`, `sass_deps {idx}` | Never pass `blocks: "sass"` and `loop_iters` together (`400`) |
| `ktime` preflight | `ktime {name, function, patch_id, check: true}` (`check: "full"` for reg wall / log K) | `blockers == []`, `facts.registers.headroom`, `suggest.request` |

## Level 1 — Chip Truth: Cold NCU (`profile`)
`launch_count: 1` selects one launch — check the returned replay pass count before claiming single-pass! Note: `profile` needs a separate plan **without** `[exec] side="any"` (refuses `exec_side_profile`) or `preferred_cluster` (fails validation).

```json
{
  "name": "my_kernel",
  "function": "my_kernel",
  "patch_id": 1,
  "profile": "metrics",
  "cache_control": "all",
  "launch_count": 1,
  "clock_control": "none",
  "metrics": [
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__t_sector_hit_rate.pct",
    "smsp__warp_issue_stalled_no_instruction_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__cycles_elapsed.avg.per_second"
  ]
}
```
- **Physical DRAM read BW (decimal TB/s):** `dram__bytes_read.sum / gpu__time_duration.sum / 1000` (`gpu__time_duration.sum` in ns; on `sm_120a` mapped to `fbpa__dram_read_bytes.sum`).
- **`read_amp = dram__bytes_read.sum / unique_logical_bytes`:** Must be `≈ 1.00×` (`> 1.05×` = L2 thrashing / unpaced TMA / missing `evict_first`).
- **Stalls:** `no_instruction > 4–5%` → shrink hot loop into target L1I (`<= 24 KiB` B200 `[E0634]`, `<= 32 KiB` B300 `[R0051]`, `[4,160, 5,184) B` executed loop on GB202 `[E0074]`); `lg_throttle > 20%` → LSU saturation; `long_scoreboard > 50%` with `dram_pct < 85%` → `< 24 MB` in flight, cold reads, or L2 critical path (go to Level 2 `ktime`).
- **Caveats:** NCU SASS instrumentation clobbers **`UP1..UP5`**; KernelScope's automatic fallback detects `UP2..UP5` only on the unnamed default profile (use `"metrics"` or `"hardware"` explicitly if you touch `UP1..UP5`). Use GPU `fill = "const"` for large cold NCU plans (`> 8 MiB` inline H5 seeds refuse). Never cite multi-pass NCU duration as a benchmark.

## Level 2 — Cross-SM & Warp Critical Path: `ktime`
- **Profile your first verified v1 baseline BEFORE refactoring:** One `ktime` stage waterfall on v1 immediately distinguishes synchronization dead zones from true DRAM/GEMM ceilings before you spend hours refactoring geometry `[U: observed B300]`.
- **Mark syntax:** Inside `__sass__` write **`.mark "qkv_done >qkv"`** / **`.mark "attn_go <qkv"`** (writing `__mark__` inside `__sass__` refuses `mark_scope`). In CUDA C write `__mark__("qkv_done >qkv");` on its own line (never two marks on one row).
- **Marks-only persistent capture** (`capture_mode: "direct"` is required near `110–128` regs):
```json
{
  "name": "my_kernel",
  "function": "my_kernel",
  "patch_id": 1,
  "capture_mode": "direct",
  "loops": "immediate",
  "points": {"marks": true, "kinds": []},
  "wait_s": 45
}
```
- **Verified `ktime_query` SQL** (read-only `SELECT`/`WITH` only — no `PRAGMA`; built-ins **`us(cy)`**, **`median(x)`**, **`pctl(x, q)`**). Base schema: `stamps(warp, point, fire, iter, mark, home, c0, c1, t, wait, gap)` (**no `cta`/`blk` column** — use `stamps.warp / 16` for CTA and `stamps.warp % 16` for warp-in-CTA on 16-warp CTAs, or join `warps(warp, cta, warp_in_cta, sm, smsp, shard, grp, exit_id, t_entry, t_exit, cy, base, wave, xl, xb)`), `points(id, kind, row, pc, text, classes, loop, shard, pair, wait_const, producer, producer_row, producers, n, med, p95, max, share, fired, at, col, note)` (mark name is in **`points.note`** via `JOIN points p ON p.id = s.point`, or in `mark_ticks.name`):
```sql
-- 1. Per-mark waterfall (us) on 17th retained firing (fire is 0-based!)
SELECT name, COUNT(*) AS n,
       ROUND(MIN(us(t)), 3) AS first_us, ROUND(median(us(t)), 3) AS med_us,
       ROUND(pctl(us(t), 95), 3) AS p95_us, ROUND(MAX(us(t)), 3) AS last_us
FROM mark_ticks WHERE fire = 16 GROUP BY name ORDER BY first_us;

-- 2. Successive mark-to-mark intervals within each warp (same launch)
SELECT from_mark, to_mark, COUNT(*) AS n,
       ROUND(MIN(us(cycles)), 3) AS min_us, ROUND(median(us(cycles)), 3) AS med_us,
       ROUND(MAX(us(cycles)), 3) AS max_us
FROM mark_steps WHERE same_launch = 1 GROUP BY from_mark, to_mark ORDER BY med_us DESC;

-- 3. Tagged producer -> consumer edges ('>edge' / '<edge')
SELECT edge, iter, n, ROUND(us(first_t), 3) AS first_us,
       ROUND(us(med_t), 3) AS med_us, ROUND(us(last_t), 3) AS last_us,
       ROUND(us(lateness), 3) AS late_us, last_sm, last_cta
FROM edge_iters WHERE iter = 16 ORDER BY last_us;
```
*(Also query `consumer_slack` for slack vs busy work.)*
- **`group_by: "die"` & `loop_uncaptured`:** `ktime_report {group_by: "die"}` groups **waits** (empty on marks-only captures — include waits or join `mark_ticks` to `warps` + live `sm_side`). Default `loops: "last"` drops earlier iterations (`loop_uncaptured` can exceed `75%`); narrow `points.sections`/`classes` + `warps.cta_ranges` (using live `sm_side` for both dies, keeping clusters whole) with `direct` + `loops: "immediate"`.
- **148-CTA SQLite & `t_entry` stagger (`[U: observed B300]`):** Fetch literal `(cy0, cy1)` first then filter `WHERE t BETWEEN <cy0> AND <cy1>` (avoids CTE timeouts). Average steady layer time across multi-layer spans `(t[k+N]-t[k])/N` and median-to-median stage deltas so CTA launch stagger cancels. Compare runs with `ktime_diff {run_a, run_b, normalize: "clock"}`; always re-time uninstrumented.

## Level 3 — Micro-Stalls, Single-Dispatch `sweep` & Same-Board Racing (`bench_pair`)
- **NEVER sweep shapes with a Python `for`-loop of `run()` calls:** Looping `run()` re-enters the dispatch queue per point, hits container scaledown windows, and scatters points across different GPU boards (`~10%` variance). Use KernelScope's native single-dispatch **`sweep {name, function, gpu_type, bench: true, points: [...]}`** (`help {topic: "speed"}`: up to 16 points, or 8 with `compare: true`, in one GPU dispatch on public serve; keep sweeps tight at 4–8 targeted points; `sweep` takes `ref` from its request alone, not the plan).
- Inspect hot regions via `sass_provenance`, `sass_pipe {block_line, loop_iters: 4}`, `sass_deps`, `sass_banks`, `profile_source`.
- Identical cubins can vary `~10%` across separate B300 boards at equal SM clock due to power/thermal headroom (`~2–3%` typical drift can flip close races: `SH_W2` row-9 looked faster across boards, then regressed **`+17..+23 / +6 / +12 µs`** on same-board ABBA `[U: observed B300]`). Race two close variants on **one board** in ABBA rounds (cap representative benches e.g. `L=16, run_vocab=0, <= 10.74 GB` Modal budget):
```json
{
  "name": "my_kernel",
  "a": {"function": "my_kernel", "patch_id": 1},
  "b": {"function": "my_kernel", "patch_id": 2},
  "bench": true,
  "outputs": "same"
}
```
- Check `timing.call` and `power_get {run_id, part: "intervals"}`. Run `run {repeat: 5}` separately and verify response **`repeat.stable == true`** (`bench: {verify_last_launch: true}` for persistent workspaces; `bench: {span: "stamps"}` on `< 20 µs` kernels, passing a **4-word-per-CTA** `%globaltimer` output buffer parameter).

## Level 4 — Hangs, Faults & Silent Corruption
- **Hangs:** Run `run {hang_snapshot: true}` (**`bench: false`**) — it already runs a `ktime` hang capture (reports the last instrumented stamp, can say `"at or after"` a wait, needs fresh `sm_side` if GPU UUID changes); reuse **`hang_snapshot.run_id`** directly in `ktime_query` (query `warps.cta`) instead of launching a redundant second `ktime {capture_mode: "hang"}`! Check: missing phase flip / double `UTCBAR` on count-1 barrier `[E0591]`; PTX `tcgen05.commit` vs SASS `UTCBAR` arrival count `[E0598]`; `expect_tx` mismatch `[E0581, E0583]`; `STS.64` mbarrier re-init vs `SYNCS.EXCH.64` `[E0582, E0584]`; divergent `@VP BRA` → `BAR.SYNC` without `WARPSYNC.ALL` or `NANOSLEEP` on divergent paths; soft grid barrier exceeding occupancy.
- **Faults (`700`/`715`/`716`) & silent mismatch:** Run `run {sanitize: true}` first — if `sanitize: true` **PASSES** while full-speed `run` faults `700` or corrupts data, suspect a manual-stall / latency race masked by sanitizer slowdown! Verify outputs via `run {compare: true, ref: "stated", repeat: 5}` and binders via `trace {scope: "block", warp: 0}`. For `sass_trace`, keep `<= 25` rows and isolate a `CL=1` reproducer before `capture_mode: "crash", profile: "dead"`. Intermittent `repeat.stable == false` → audit `.STRONG.GPU` / `CCTL.IVALL`, proxy fences, or unreset zero-filled workspaces.
