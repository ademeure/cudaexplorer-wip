# Fixed GPU clocks on a dedicated box

A GPU's clocks move with load, power and temperature, so the same kernel times differently from
run to run, and a cycle count converts to a different time each run. On a dedicated box (a
self-hosted GPU server, for example) the host's admin can fix the clocks in advance with `nvidia-smi`. KernelBox then
notices that they are fixed, records the values on every result, and keeps Nsight Compute from
moving them. Nothing in CUDA Explorer ever sets a clock, and the serve never gets the privilege to:
locking clocks needs root, and we run no root-owned path from the web to the GPU's power settings.

## Fixing the clocks at boot

The self-host install prints a root unit for the admin to install:

```sh
install.sh --lock-clocks 2550,14001      # SM MHz, then memory MHz (memory is optional)
```

The install checks the values against every GPU's supported clocks
(`nvidia-smi --query-supported-clocks`), because one unit fixes them all. The SM value must be one
of the board's listed steps, at the memory clock given or else at the top one, so a typo refuses.
The driver may still apply another value than the one asked for: an RTX 5070 asked for
`2497,14001` runs at 2490 MHz SM and 13801 MHz memory. So the declaration records what NVML
reads once the locks took, never the request. The install then prints the unit as
a `sudo tee ... <<'EOF'` block, followed by `systemctl daemon-reload`, `enable` and `restart`. The
admin runs those lines as root, once. The install itself never runs anything as root, and the
unit goes in as text the admin can read, never from a file that a user's process could change
before the `sudo` step. A rerun keeps the choice. `--no-lock-clocks` and an uninstall both print
the commands that remove the unit.

The unit (`studio/cloud/selfhost/installer.py:clocks_unit`) does the following:

- It runs only `/usr/bin/nvidia-smi`, where the NVIDIA driver's packages and its .run installer
  put it, never one a user put first on `PATH`. The install refuses unless that file and every
  directory above it are real (no symlink), root's and writable by nobody else, so no user can
  change what root runs (`installer.py:root_smi`). A box with another layout locks its clocks by
  hand, as below.
- It turns persistence mode on first, because a driver that goes idle without it drops the lock.
- It runs `--lock-gpu-clocks=SM,SM` and `--lock-memory-clocks=MEM,MEM`.
- Last, it reads the clocks back (`nvidia-smi --query-gpu=index,count,clocks.current.sm`, and
  `clocks.current.memory` when memory is locked) and writes them as the declaration
  `/run/kernelgod/clocks` (`sm_mhz=2490 memory_mhz=13801`), so the declaration exists only when
  every lock took, and it holds what the board applied. Every GPU must read a number from 95 % of
  the request up to the request. Until all do, it reads again each second, ten times, so a clock
  still settling after the lock is never declared, and a lock that did not take (an idle clock far
  below the request) fails the start. With several GPUs a domain whose readings differ is written
  as a range. A failed query, a GPU missing from the answer or clocks that never settle fail the
  start with a `kernelgod-clocks:` line in its journal, and nothing is declared.
- It is ordered before `user.slice`, so before every user's systemd manager (each
  `user@UID.service` comes after its `user-UID.slice`, which comes after `user.slice`). Every
  self-host instance on the box, each its own user,
  starts its serve on fixed clocks. It gives up after 60 s rather than hold up the boot.
- `ExecStopPost` resets the clocks after a stop and after a start that failed halfway, and the
  declaration goes with the unit's runtime directory.
- Its values are literals, re-parsed from the saved choice on every rerun, so editing
  `install.json` cannot change what root runs.

On a box without the self-host install, the same steps by hand, as root:

```sh
nvidia-smi --persistence-mode=1
nvidia-smi --lock-gpu-clocks=2550,2550 --lock-memory-clocks=14001,14001
nvidia-smi --query-gpu=clocks.current.sm,clocks.current.memory --format=csv,noheader,nounits
mkdir -p /run/kernelgod && echo "sm_mhz=SM memory_mhz=MEM" > /run/kernelgod/clocks
```

Here SM and MEM are the two numbers the query printed, which are what the board applied. With
several GPUs the query prints a line for each, and a domain whose GPUs differ is declared as a
range, `sm_mhz=LO-HI`.

The declaration takes ranges too (`sm_mhz=1500-2100`). Without it, KernelBox does not see a hand
lock at all, application clocks (`nvidia-smi -ac`) included, as the next section says.

## Choosing the values

Lock the SM clock at or below what the board sustains under its heaviest load. A lock above that
is not fixed, because the power or thermal limit pulls the clock below it under a tensor-core
load, and the clock moves again. Lock the memory clock at the board's top memory clock, the one it
runs at under every load, so a light kernel does not see memory drop to a lower P-state.

`studio/kernelbox/scripts/clock_floor.py` measures this on the board itself:

- It runs a bf16 tensor-core MMA loop for 60 s (long enough to heat up), an FFMA loop and a DRAM
  copy. Each is a small kernel it compiles with NVRTC, so it needs no cuBLAS (the GPU install's
  torch has none).
- It samples NVML every 20 ms on the same board, found by its UUID.
- It recommends the highest supported SM clock at or below the MMA loop's 10th-percentile clock
  (`kernelbox/clock_lock.py:recommend_lock`). It recommends nothing when NVML failed or settled
  no sample during a load, because that load's floor is then unknown.

After the lock, `clock_floor.py --check` reruns the loads. It reports `held: true` only when
KernelBox reads the clocks as fixed and every SM and memory sample sat inside the lock. Both modes
only read. Run them from the GPU install's venv, with no other work on the GPU.

The MMA loop is `mma.sync`, the heaviest tensor load on sm_120 boards such as the RTX 5070. On
sm_100 and sm_90 boards, tcgen05 and wgmma run hotter, so there the recommendation can sit above
what a real GEMM sustains: check it with a real GEMM before relying on it.

The values for an RTX 5070 come from that script, run on the box itself, and are not measured
yet.

## What KernelBox reads

NVML has no call that returns locked clocks. Its other answers (the current performance level's
clock limits, the P-state's range, the clocks-event reasons, the application clocks) are not known
to show a lock on any board yet, and application clocks are a target a board may boost past, not
a lock. So `kernelbox/clock_lock.py:judge` decides from the host's declaration
(`clock_lock.py:declared`) alone.

A read-only probe on two unlocked boards on Modal shows why those answers cannot decide it. The
boards were an RTX PRO 6000 Blackwell Server Edition and a B200, both on driver 610.57.04,
probed on 2026-10-24 by `clock_lock.py:read_signals` with no CUDA context, with one, and under a bf16 matmul:

- The current performance level's limits (`nvmlDeviceGetCurrentClockFreqs`) and the P-state's
  range span the board's whole SM range (180-2430 MHz and 120-1965 MHz), yet both already pin
  memory to one value (12481 MHz and 3996 MHz). So a memory range of one value is no lock.
- Under load, the B200 ran at its maximum SM clock, 1965 MHz, for every sample. So an SM clock
  equal to the maximum is no lock either.
- NVML read the application clocks as equal to their defaults, and `nvidia-smi -q` reports
  application clocks as deprecated on this driver.
- The clocks-event reasons were 0 under load on both, and 1 (idle) on the B200 with no context.

A locked board's answers are still unmeasured, so the declaration decides:

- The file must be a regular file, not a symlink (it is opened without following one), and it
  and its directory must belong to root with nobody else able to write them.
- NVML's current SM and memory clocks must lie inside the declared ranges, so a lock lost to a
  driver reload does not read as fixed.

The verdict is `locked` (with its `sm_mhz` and `memory_mhz` ranges), `unlocked` (no declaration)
or `unknown` (NVML did not answer, or it disagrees with the declaration, which the verdict keeps as
`declared`). The other NVML answers ride along as `seen` on every verdict, so a board can show
later whether they mark a hand lock. The nvidia-smi csv fallback (no NVML in the worker) is
always `unknown`. In a container where everything runs as root, "root's alone" proves nothing,
but nothing there writes a declaration.

## What changes when the clocks are fixed

- **Every result.** The clock sample on each result (`gpu.clocks_mhz`) carries `lock`, and
  KernelScope's `run_provenance` keeps the declared values as `execution.gpu.clocks_fixed`, marked
  `held: false` when NVML did not confirm them after the run. Runs, timing, ktime captures, SASS
  traces, profiles and pair verdicts all record the values that way.
- **NCU.** Nsight Compute's own clock control (`base`, `boost` or `reset`) would move the admin's
  clocks for every user of the GPU while it profiles, and nothing promises that its unlock
  restores them.
  - A profile that names no `clock_control` (the page's default, "auto") runs with `none`.
    `report.clock.fixed` and the `summary_header` then say "fixed by the host at SM 2550 MHz,
    memory 14001 MHz". The declaration is the frame: when NVML read other clocks just before the
    profile, the profile still records the declared values, marks them `held: false` and says
    what NVML read, and `measure_clock` gives the clock it actually ran at.
  - An explicit `base` or `boost` refuses before ncu starts.
  - Every ncu command line is built in one place (`_ncu_profile.py:build_ncu_worker_command`),
    and that place refuses a clock control other than `none` while a declaration exists. So a
    direct capture (`python -m kernelbox.ncu_capture`, a `KernelSession` with `profile_ncu`) is
    held to it too.
  - A profile at fixed clocks is a different frame from one at free clocks, so the profile diff
    keeps them apart (`compare_key.clock_fixed`, blocker `clock_fixed_mismatch`).
- **The page.** The Kernel time card shows a quiet "clocks fixed · SM 2550 MHz" pill beside its
  steadiness pill, with both values on hover. The NCU card's clock chip reads "clocks fixed".
  Both read "clocks fixed?" when NVML did not confirm the declared values, and the hover says so.

When the clocks are not fixed, nothing changes: NCU profiles at base as before, and the page shows
what it showed before.
