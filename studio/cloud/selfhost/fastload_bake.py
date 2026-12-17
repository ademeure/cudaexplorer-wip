#!/usr/bin/env python3
"""A self-host release's fast-load bake. kernelgod.py:bake_fastload runs it with the release's own interpreter and
child_env, so SASS_SCHED_DATA is <release>/sched, and what the serve's first schedules would otherwise build lands
in <release>/sched/_fastload before the release serves. It runs the hosted image's bake, studio/cloud/warm.py, in
four steps, each in a process of its own, as the image's bake runs it:

1. ``warm.py ARCH`` for each ARCH: the conservative and exact tables, prewarmed, with the arch's rw_synth tier;
2. ``warm.py A --rw-only`` for every other arch with an rw_synth artifact, because the fleet's evidence file is
   written only from modules whose rw_synth tier was a fast-load hit (sass_sched/rowrw.py:_EvidenceFile.write);
3. ``warm.py ARCH --fleet`` for the first ARCH: the fleet's evidence file, which that fresh process writes on its
   first read that needs every arch's evidence;
4. ``warm.py ARCH [ARCH ...] --check``: whether every entry the serve's first loads look up is there and would be
   read, each looked up as the serve looks it up, building nothing. A step's exit status alone does not say so,
   because the cache's writers give up quietly (a full disk, an unwritable _fastload) and step 3 can be answered
   from a copied answers store without reading the fleet.

An entry already there with the same inputs and code, such as one an older release made and hotupdate.prepare
linked into this one, is read, not built again. The bake stops at the first step that fails and exits 1, its last
line naming that step and, for the check, what is missing; it exits 0 when every step did its part.

    fastload_bake.py ARCH [ARCH ...]
"""
import os
import subprocess
import sys
import time

#: this release's repo, by the layout: this file is in studio/cloud/selfhost/ under it
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
WARM = os.path.join(REPO, "studio/cloud/warm.py")
SCHEMAS = os.path.join(REPO, "sass-isa/schemas")


def fleet_archs() -> list:
    """The archs whose rw_synth tier the fleet's evidence reads: each schema folder with an rw_synth.json.gz, as
    sass_sched/rowrw.py:fleet_artifacts lists them."""
    try:
        names = sorted(os.listdir(SCHEMAS))
    except OSError:
        return []
    return [d for d in names if os.path.isfile(os.path.join(SCHEMAS, d, "rw_synth.json.gz"))]


def steps(archs: list) -> list:
    """[(warm.py's arguments, what the step bakes)] for ``archs``, in the order they run."""
    out = [([a], f"{a}'s tables") for a in archs]
    out += [([a, "--rw-only"], f"{a}'s rw_synth tier") for a in fleet_archs() if a not in archs]
    out.append(([archs[0], "--fleet"], "the fleet's row evidence"))
    out.append(([*archs, "--check"], "the check of the fast-load cache"))
    return out


def main(argv: list) -> int:
    if not argv:
        print("usage: fastload_bake.py ARCH [ARCH ...]", file=sys.stderr)
        return 2
    # SASS_SCHED_RS=0 leaves out warm.py's Rust phase. A self-host install reaches the scheduler only through the
    # loader, which hands out Python's, and offers neither fill_cubin nor the assembler's --sched, the only callers
    # of the Rust scheduler's context; baking it would only cost the bake's time and fail the bake, or leave the
    # guests' folder unsealed, whenever one arch's Rust export failed.
    env = dict(os.environ, SASS_SCHED_RS="0")
    for args, what in steps(argv):
        started = time.monotonic()
        # the check's lines are read, so that the bake's own last line can name what it found missing
        check = "--check" in args
        run = subprocess.run([sys.executable, WARM, *args], stdin=subprocess.DEVNULL, text=True, env=env,
                             stdout=subprocess.PIPE if check else None,
                             stderr=subprocess.STDOUT if check else None)
        took = time.monotonic() - started
        said = (run.stdout or "").strip().splitlines()
        if said:
            print("\n".join(said), flush=True)
        if run.returncode:
            # a SIGKILL is what the bake's scope sends at its MemoryMax (kernelgod.py:FASTLOAD_BAKE_MEMORY)
            rc = run.returncode
            how = f"was killed by signal {-rc}" if rc < 0 else f"exited {rc}"
            print(f"fastload_bake: {what} FAILED: warm.py {' '.join(args)} {how} after {took:.1f} s"
                  + (f": {said[-1]}" if said else ""), flush=True)
            return 1
        print(f"fastload_bake: {what} in {took:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
