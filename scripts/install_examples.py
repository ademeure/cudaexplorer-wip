"""Build the first kernel once or install the complete gallery in a personal studio."""
from __future__ import annotations

from pathlib import Path
import sys

from lineinfo_split import starting_kernels

# The exit status when the examples are incomplete but the studio can start.
INCOMPLETE = 3


def _group(data, work, arch, names, directory):
    # Every process has its own offline compiler context and progress record.
    Path(directory).mkdir()
    starting_kernels.begin(directory)
    report = starting_kernels.install(data, work, arch, only=names, journal_dir=directory)
    return report, starting_kernels.read_record(directory)


def _image_groups(rows, jobs):
    """A kernel must see its reference before it can pin that version."""
    groups = [[] for _ in range(min(jobs, len(rows)))]
    owners = {}
    for row in rows:
        # The manifest requires a reference to an earlier non-guest kernel.
        group = owners[row.ref] if row.ref else min(groups, key=len)
        owners[row.name] = group
        group.append(row.name)
    return [group for group in groups if group]


def _build_image(data, work, arch, jobs):
    """Build disjoint kernels into a new image. Existing projects always install serially."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    import tempfile

    rows = [r for r in starting_kernels.rows() if not r.guest and not r.retired]
    names = [r.name for r in rows]
    with tempfile.TemporaryDirectory() as tmp:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            parts = [pool.submit(_group, data, work, arch, group, str(Path(tmp, str(i))))
                     for i, group in enumerate(_image_groups(rows, jobs))]
            groups = [part.result() for part in parts]
    records = [rec for _, rec in groups]
    combined = {"schema": starting_kernels.SCHEMA, "finished": False}
    for key in ("started", "done", "failed", "kept"):
        entries = {name for rec in records for name in rec.get(key, ())}
        combined[key] = sorted(entries) if key in ("failed", "kept") else [n for n in names if n in entries]
    work_sha = {name: sha for rec in records for name, sha in rec.get("work_sha", {}).items()}
    if work_sha:
        combined["work_sha"] = work_sha
    if (combined["kept"] or set(combined["started"]) != set(combined["done"]) | set(combined["failed"])):
        raise SystemExit("The example builders returned an incomplete gallery.")
    starting_kernels.write_record(data, combined)
    return dict(installed=combined["done"], kept=[], failed={
        name: reason for report, _ in groups for name, reason in report["failed"].items()
    }, unbuildable=[name for report, _ in groups for name in report["unbuildable"]])


def install(data, work, arch, gallery, *, image_jobs=0):
    key = "gallery" if gallery else "starter"
    rec = starting_kernels.read_record(data)
    if rec is not None and rec.get("finished") and rec.get("local_set") in (key, "gallery"):
        return True
    if not gallery and rec is None and (Path(data) / "format.json").exists():
        # Respect an existing workspace with no starter history.
        return True
    if not image_jobs:
        starting_kernels.begin(data)
    # Turing can run ordinary CUDA and compare a reference, but cannot build
    # inline SASS. RMSNorm has a CUDA reference and two launch plans.
    first = "demo_plans_timing" if arch == "sm_75" else starting_kernels.default_kernel()
    if not first:
        raise SystemExit("No default example is listed in the starter manifest.")
    print("Installing the gallery." if gallery else "Building the first example.", flush=True)
    report = (_build_image(data, work, arch, image_jobs) if image_jobs else
              starting_kernels.install(data, work, arch, only=None if gallery else [first]))
    unavailable = set(report["unbuildable"]) if gallery else set()
    for name in sorted(unavailable):
        print(f"Unavailable for {arch} · {name}. {report['failed'][name]}", file=sys.stderr)
    failed = {k: v for k, v in report["failed"].items() if k not in unavailable or k == first}
    for name, reason in failed.items():
        print(f"Could not build {name}. {reason}", file=sys.stderr)
    # The other examples and the studio work without one that failed. Without the first there is nothing to open.
    if first in failed or len(failed) > len(report["installed"]):
        if image_jobs:
            raise SystemExit("A new image needs these examples. See the messages above.")
        # A person can still open the studio and use New kernel. The unfinished
        # record makes the next start build the examples again.
        print("CUDA Explorer starts without these examples and builds them again on the next start. "
              "If that fails too, add --verbose and report the message.", file=sys.stderr, flush=True)
        if rec := starting_kernels.read_record(data):
            starting_kernels.write_record(data, rec | {"finished": False})
        return False
    # A one-kernel install is complete on this host. Keep the normal started,
    # done and source hashes so a later gallery install respects edits and deletions.
    rec = starting_kernels.read_record(data)
    if rec is None:
        raise SystemExit("Could not read the starter install record.")
    print(f"Examples for {arch}. Installed {len(report['installed'])}, kept {len(report['kept'])}, "
          f"unavailable on this target {len(unavailable)}, failed {len(failed)}.", flush=True)
    if failed:
        print("The next start builds the failed examples again.", file=sys.stderr, flush=True)
    # One that failed but this target can build stays unfinished, so the next start tries it again.
    rec.update(finished=not failed, local_set=key)
    starting_kernels.write_record(data, rec)
    return True


def require_identity(arch):
    """Stop the image now when a process that compiles and then checks a patch, as each example's builder
    does, gets no verifier identity: every check would pass and record nothing verified (release r16 lost every
    starter so, to a knob env.tsv did not declare). starters_unverified_by_tools judges the outcome."""
    import rsi_core.toolkit  # noqa: F401 - what a build loads before it checks a patch
    from kerneltools.sassedit import identity, verdict
    if verdict.current_identity(arch, capture=True) is None:
        raise SystemExit("The examples' patches could not be recorded verified here, because the verifier "
                         f"has no identity: {identity.last_refusal()}")


def starters_unverified_by_tools(data, work, arch):
    """``(patches judged, [(kernel, label, why)])``: what stops an image, judged from what the bake meant to
    build. Each starter a whole install patches on ``arch`` (starting_kernels.patched_starters) must end
    with an active patch whose version was frozen (no version_warning) and is in the store. Every SASS patch
    version of the gallery, a version whose cubin was made from another (versions.is_cubin_derived; an
    inline SASS patch's lineage kind is "inline-sass"), must be verified or unverified for a reason of its
    own (verdict.tools_reason), looked up in its kernel's own verdict store, which a fresh studio serves its
    verdict from (serve/verdict.py data_cubin_verdict), so a later verified record of the same bytes wins
    over any reason kept before it."""
    from kerneltools.sassedit import verdict
    from lineinfo_split import items, product_cache, starting_kernels, versions
    from lineinfo_split.patch_stack import PatchesCorrupt, _load_patches, working_state
    from lineinfo_split.tutorial import VERIFY_JOIN_S

    judged, bad, judged_ids = 0, [], set()
    for doc in items.list_items(data, versions.KIND):
        desc, kernel = doc.get("meta") or {}, doc.get("kernel")
        if not versions.is_cubin_derived(desc):         # a SASS patch, a text edit or a reschedule
            continue
        label = desc.get("label") or desc.get("id")
        path = versions.resource_path(data, desc, "cubin")
        if path is None or not isinstance(kernel, str):
            bad.append((kernel, label, "its cubin is not in the store"))
            continue
        cubin = Path(path).read_bytes()
        with product_cache.scope(data, work, kernel):
            why = verdict.tools_reason(verdict.lookup(cubin))
        judged += 1
        judged_ids.add((kernel, desc.get("id")))
        if why == verdict.DEFERRED_WHY:
            why += (f" (the bake's build waits tutorial.VERIFY_JOIN_S, {VERIFY_JOIN_S:.0f} s, for each check: "
                    "build the image again, or raise it where the checks are that slow)")
        if why:
            bad.append((kernel, label, why))
    for name in starting_kernels.patched_starters(arch):
        try:
            state = working_state(data, work, name)
            rec = (_load_patches(work, name).get("patches") or {}).get(str(state.get("patch"))) or {}
        except PatchesCorrupt as e:
            bad.append((name, "patches", f"its patch records cannot be read: {e}"))
            continue
        label = f"p{state.get('patch')}"
        if not state.get("patch"):
            bad.append((name, "no patch", "it ends with no SASS patch: its build failed or applied none "
                                         "(the messages above say why)"))
        elif rec.get("version_warning"):
            bad.append((name, label, f"its patch's version was not frozen: {rec['version_warning']}"))
        elif (name, versions.content_id(state.get("patch_version"))) not in judged_ids:
            bad.append((name, label, "its active patch has no version in the store"))
    return judged, bad


def seed(data, work, arch):
    """Only a fresh image is disposable. Never race a user's resume record or edited file. An image whose
    starters' patches end unverified because of the tools is refused, so it never ships them."""
    import shutil
    import tempfile
    from lineinfo_split.inline_sass.errors import arch_supported

    if any(Path(data).iterdir()) or any(Path(work).iterdir()):
        raise SystemExit("Building an image requires empty project directories.")
    sass = arch_supported(arch)[0]
    if sass:
        require_identity(arch)
    with tempfile.TemporaryDirectory() as tmp:
        store, projects = Path(tmp, "data"), Path(tmp, "work")
        store.mkdir()
        projects.mkdir()
        install(str(store), str(projects), arch, True, image_jobs=4)
        judged, bad = starters_unverified_by_tools(str(store), str(projects), arch)
        if bad:
            raise SystemExit("These starters' patches end unverified because of the tools, not the "
                             "kernels: " + " | ".join(f"{k} ({label}): {why}" for k, label, why in bad))
        print(f"Judged {judged} SASS patch(es) of the gallery: each is verified or unverified for "
              "its own reason.", flush=True)

        def generated(folder, names):
            path = Path(folder)
            # Match cloud persistence. A rebuild can recreate compiler caches,
            # but the verification records must travel with the original bytes.
            if path.name == ".products" and path.parent.parent == projects:
                return set(names) - {"verdicts"}
            return set()

        shutil.copytree(store, data, dirs_exist_ok=True)
        shutil.copytree(projects, work, dirs_exist_ok=True, ignore=generated)


if __name__ == "__main__":
    data, work, arch, mode = sys.argv[1:]
    if mode == "image":
        seed(data, work, arch)
    elif not install(data, work, arch, mode == "gallery"):
        sys.exit(INCOMPLETE)
