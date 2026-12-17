"""Image build, seed/tutorial baking, and startup seed/tutorial offer mixin for app.Deployment."""
from __future__ import annotations

import functools
import hmac
import json
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path


def _app():
    return sys.modules["app"]


FAST_REPO_UNUSED = {
    "regen-rs": ["sass-isa/regen-rs"],
    "migrate": ["sass-isa/tools/migrate"],
    "tests": ["*/tests"],
    "docs": ["*/docs"],
    "pre_bit_fixes": ["sass-isa/schema.json.pre_bit_fixes"],
}
# Keep runtime legality rules, seed kernels, and the docs the ISA viewer serves (viewer/server/http.py _DOC_PATHS).
FAST_REPO_KEEP = ("sass-isa/tools/migrate/replay/decoder/ctllaw.py",
                  "studio/kernelscope/tests/kernels",
                  "sass-isa/docs/METRICS.md")

_LINKS = None


def _requirements() -> list:
    lock = _app().REPO / "scripts/venv_requirements.txt"
    return [line for line in lock.read_text().splitlines() if line and not line.startswith("#")]


def _has_prefix(rel: str, prefixes) -> bool:
    return any(rel == p or rel.startswith(p + "/") for p in prefixes)


def _added_early(path) -> bool:
    """Whether a repo path is in a tree the image adds before the rest of the repo: sass-isa/, core/
    and each NATIVE_LIBS crate."""
    rel = Path(path).as_posix().removeprefix("./")
    return Path(rel).parts[:1] in (("sass-isa",), ("core",)) or _has_prefix(
        rel, (d for d, _s, _p in _app().NATIVE_LIBS))


#: the part of torchgraph/ a hosted image carries: the op-dump reader, the H5Web viewer bundle and the
#: reference-kernel alias, plus the custom-op tracker that importing torch_graph loads once torch is
#: loaded. The rest is PyTorch capture, which the image has no torch for.
TORCHGRAPH_READER = ("torchgraph/LICENSE", "torchgraph/pyproject.toml", "torchgraph/tg_opdump",
                     "torchgraph/torch_graph/__init__.py", "torchgraph/torch_graph/custom_ops.py",
                     "torchgraph/torch_graph/cuda_ref_kernels", "torchgraph/torch_graph/h5web_bundle")


def _not_hosted(path) -> bool:
    """Whether a repo path stays out of the hosted image's repo copy beyond _repo_ignore: the course,
    and torchgraph/ beyond its reader, together with the torch-graph tests that need the torch it lacks."""
    local = ("INSTALLER.json", "README.md", ".gitignore", "deploy.py", "local.py", "docs", "tests",
             "extra-tests/torchgraph", "scripts/check_install.py", "scripts/editor", "scripts/modal_account.py",
             "scripts/serve.py", "scripts/worker_access.py")
    rel = Path(path).as_posix().removeprefix("./")
    # Modal prunes a directory as soon as its name is ignored, so torchgraph/torch_graph itself stays
    if rel.startswith("torchgraph/") and rel != "torchgraph/torch_graph" and not _has_prefix(rel, TORCHGRAPH_READER):
        return True
    return _has_prefix(rel, (*_app()._COURSE_TREES, *local))


def _bins() -> dict:
    a = _app()
    from kernelbox import modal_bins
    from rsi_core.io import sha256_file
    d = Path(os.environ.get("KBOX_MODAL_BINS_DIR") or a.REPO / "studio/kernelbox/build/modal-bins")
    try:
        # sass is the pinned ENGINE build, as ever; cuda-edit the bytes its manifest records, as the
        # KernelBox deploy checks them (kernelbox.release_bins)
        cuda = json.loads((d / modal_bins.MANIFEST).read_text())["binaries"]["cuda-edit"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"{d / modal_bins.MANIFEST} names no sha256 for cuda-edit "
                         f"({type(exc).__name__}: {exc}): rerun uv run deploy.py --verbose from a clean clone (docs/modal.md)") from None
    wants = {"sass": (modal_bins.PIN["sass"]["sha256"], "the pinned sass"),
             "cuda-edit": (cuda, "its manifest's cuda-edit")}
    out = {}
    for name, (want, what) in wants.items():
        p = d / name
        if not p.is_file():
            raise SystemExit(f"{p} is missing: rerun uv run deploy.py --verbose from a clean clone (docs/modal.md)")
        if sha256_file(p) != want:
            raise SystemExit(f"{p} is not {what} (sha256 {str(want)[:12]})")
        out[name] = p
    return out


def _package_schema_arches() -> set:
    a = _app()
    from kernelbox import release_package
    return set(release_package.FAST_ARCHES) | set(a.ARCHES.split(",")) | {a.SERVE_FALLBACK_ARCH}


def _fast_repo_cut(rel: str):
    """The FAST_REPO_UNUSED cut repo-relative `rel` falls under, or None."""
    if _has_prefix(rel, FAST_REPO_KEEP):
        return None
    parts = rel.split("/")
    for cut, pats in FAST_REPO_UNUSED.items():
        for pat in pats:
            if pat.startswith("*/") and (pat[2:] in parts[:-1] or rel == pat[2:]):
                return cut
            if not pat.startswith("*/") and (rel == pat or rel.startswith(pat + "/")):
                return cut
    return None


def _fast_ignore(rel: str, keep_arches) -> bool:
    parts = rel.split("/")
    if (len(parts) >= 3 and parts[:2] == ["sass-isa", "schemas"]
            and re.fullmatch(r"sm_\d+[af]?", parts[2]) and parts[2] not in keep_arches):
        return True
    return bool(_fast_repo_cut(rel) or _has_prefix(rel, (link for link, _t in _inner_links())))


def _inner_links() -> list:
    global _LINKS
    if _LINKS is None:
        a = _app()
        repo = os.path.realpath(a.REPO)
        found = []
        for top in ("sass-isa", "core"):
            for d, ds, fs in os.walk(a.REPO / top):
                rel_d = Path(d).relative_to(a.REPO)
                ds[:] = [x for x in ds if x not in a._NEVER]
                for n in sorted(fs + [x for x in ds if os.path.islink(Path(d) / x)]):
                    p = Path(d) / n
                    rel = (rel_d / n).as_posix()
                    if not os.path.islink(p) or a._repo_ignore(Path(rel)):
                        continue
                    real = os.path.realpath(p)
                    if not real.startswith(repo + "/") or not os.path.exists(real):
                        continue
                    if a._repo_ignore(Path(os.path.relpath(real, repo))):
                        continue
                    found.append((rel, os.readlink(p)))
        _LINKS = sorted(found)
    return _LINKS


def _link_command(links) -> str:
    r = _app().R
    return " && ".join(f"ln -sfn {shlex.quote(t)} {shlex.quote(f'{r}/{rel}')}" for rel, t in links)


def tutorials_now(tut, data_dir: str | None = None):
    if not isinstance(tut, dict) or not isinstance(tut.get("upgraded"), dict) or not tut["upgraded"]:
        return tut
    try:            # never raises into status(): any bad record (deep nesting, NaN, ...) is no record
        from lineinfo_split.items.workspace_records import read_tutorials
        rec = read_tutorials(data_dir or f"{_app().STATE}/data")
        hists = rec.get("upgraded") if rec.get("schema") == "tutorial-offered@1" else None
    except Exception:                             # noqa: BLE001
        return tut
    if not isinstance(hists, dict):
        return tut
    up, back = dict(tut["upgraded"]), {}
    for name, u in tut["upgraded"].items():
        hist = hists.get(name)
        last = hist[-1] if isinstance(hist, list) and hist and isinstance(hist[-1], dict) else {}
        if (isinstance(last.get("restored_at"), str) and isinstance(u, dict)
                and isinstance(u.get("to"), str) and last.get("to") == u["to"]):
            back[name] = {"at": last["restored_at"],
                          "to": last.get("from") if isinstance(last.get("from"), str) else None}
            del up[name]
    if not back:
        return tut
    out = {k: v for k, v in tut.items() if k != "upgraded"}
    if up:
        out["upgraded"] = up
    out["restored_since"] = back
    return out


def tutorial_set(seed: "str | None" = None) -> "str | None":
    """The digest of the tutorial set this image ships, as its bake recorded it in the seed, or
    None. The serve's offer computes the same digest from the same files at run time. The record
    is a head of the seed's store, so it is read as its view renders it, which never writes."""
    a = _app()
    try:
        from lineinfo_split.items.workspace_records import read_tutorials
        rec = read_tutorials(os.path.join(seed or a.SEED_DIR, "data"))
    except Exception:                             # noqa: BLE001 — no record is no digest
        return None
    got = rec.get("set") if isinstance(rec, dict) and rec.get("schema") == a.OFFERED_SCHEMA else None
    return got if isinstance(got, str) and got else None


def took_tutorials(state: str) -> bool:
    """Whether the store under ``state`` holds the tutorial offer's record, so an earlier image gave
    this workspace the tutorial set. It only reads: the serve may be writing the store already."""
    from lineinfo_split.items import heads
    from lineinfo_split.items.workspace_records import TUTORIAL_FILE, TUTORIAL_HEAD, TUTORIAL_OWNER
    data = os.path.join(state, "data")
    if os.path.isfile(os.path.join(data, TUTORIAL_FILE)):
        return True
    try:
        return bool(heads.read(data, TUTORIAL_OWNER, TUTORIAL_HEAD))
    except Exception:                             # noqa: BLE001 — no readable store holds no record
        return False


def _offer_timed_out(exc: BaseException) -> bool:
    """Whether an offer that raised ran out its time limit, rather than failing at once (a
    refused connection, a serve that stopped mid-reply, an HTTP error)."""
    return isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError)


def _studio_native_files(a):
    """Share the installer's builds with the studio. Only include these
    source directories and their finished libraries. The image checks their
    source stamps with native_libs.py before installing the gallery.
    """
    roots = tuple(folder for folder, _, _ in a.NATIVE_LIBS)
    products = {Path(folder, "target", "release", f"lib{name}.so")
                for folder, name, _ in a.NATIVE_LIBS}
    for rel in sorted(products):
        if not (a.REPO / rel).is_file():
            raise RuntimeError(f"The installer did not build {rel}. Run uv run deploy.py --verbose.")
    parents = {parent for product in products for parent in product.parents}

    def ignore(path):
        path = Path(path)
        if path in products or path in parents:
            return False
        return ("target" in path.parts or not _has_prefix(path.as_posix(), roots)
                or a._repo_ignore(path))

    return ignore


def _python_command(install: bool = True) -> str:
    """The image's Python. Modal's add_python mounts CPython 3.12.1, whose SQLite is older than the
    item store's SQLITE_MIN, so this build step fetches python-build-standalone's newer
    CPython 3.12 (PY_STANDALONE_URL), checks it against PY_STANDALONE_SHA256 and copies it over the
    old one in /usr/local, keeping the site-packages already there. Then `python` must link
    SQLITE_MIN or newer, or the build stops here, well before the seed bake would. ``install``
    False gives the check alone, for a test."""
    a = _app()
    want = ".".join(map(str, a.SQLITE_MIN))
    check = ('python -c "import sqlite3, sys; v = sqlite3.sqlite_version; '
             f"sys.exit(f'python: SQLite {{v}} is older than {want}, which the item store needs "
             "(json_valid flags), so the image is not built') "
             f"if sqlite3.sqlite_version_info < {a.SQLITE_MIN} "
             "else print(f'python: {sys.version.split()[0]} with SQLite {v}')\"")
    if not install:
        return check
    return ('T="$(mktemp -d)" && '
            f'curl -sSfL -o "$T/py.tar.gz" {a.PY_STANDALONE_URL} && '
            f'echo "{a.PY_STANDALONE_SHA256}  $T/py.tar.gz" | sha256sum -c --quiet - >/dev/null 2>&1 && '
            'tar -xzf "$T/py.tar.gz" -C "$T" && rm -rf "$T"/python/lib/python3.*/site-packages && '
            'cp -a --remove-destination "$T/python/." /usr/local/ && rm -rf "$T" '
            "|| { echo 'python: the standalone CPython did not download, match PY_STANDALONE_SHA256 or "
            "install, so the image is not built'; exit 1; }; " + check)


def _native_libs_check_command() -> str:
    """The image's check, once its whole tree is in, that each native library loads with its stamp
    through its own loader (scripts/native_libs.py); a library that does not fails the image build.
    It names every library the image built (--only)."""
    a = _app()
    return f"python {a.R}/scripts/native_libs.py --only " + ",".join(f"lib{s}" for _d, s, _p in a.NATIVE_LIBS)


def _pylink_command() -> str:
    """The build command that links each PYLINKS package under PYLINK_DIR."""
    a = _app()
    return " && ".join([f"mkdir -p {a.PYLINK_DIR}"] + [
        f"ln -sfn {shlex.quote(f'{a.R}/{rel}')} {shlex.quote(f'{a.PYLINK_DIR}/{name}')}"
        for name, rel in a.PYLINKS.items()])


def _import_ptxas_command() -> str:
    """The build step that ships the import check's exact ptxas builds (lineinfo_split/import_ptxas.py,
    studio/kernelscope/docs/IMPORT_BINARY.md) in IMPORT_PTXAS/<version>/ptxas: each NVIDIA cuda_nvcc archive its
    pin names, refused unless its sha256 matches, then the binary inside, refused the same way. It
    runs when the image is built; the serve downloads nothing."""
    a = _app()
    pins = json.loads(a.IMPORT_PTXAS_PINS.read_text())
    if pins.get("schema") != "lineinfo-split/import-ptxas-pins@1":
        raise RuntimeError(f"{a.IMPORT_PTXAS_PINS} is not an import-ptxas-pins@1 file")
    # Download and verify the four independent archives in separate directories.
    # Wait for every job, even on failure, before cleanup or installing anything.
    steps = ['T="$(mktemp -d)" || exit 1', """trap 'rm -rf "$T"' EXIT"""]
    waits = ["failed=0"]
    install = ['[ "$failed" = 0 ]']
    for n, (version, pin) in enumerate(sorted(pins["ptxas"].items())):
        arc, member = pin["archive"], shlex.quote(pin["member"])
        out = shlex.quote(f"{a.IMPORT_PTXAS}/{version}")
        job = " && ".join([
            f'mkdir "$T/{n}" && cd "$T/{n}"',
            f'curl -sSfL -o a.tar.xz {shlex.quote(arc["url"])}',
            f'echo "{arc["sha256"]}  a.tar.xz" | sha256sum -c --quiet -',
            f'tar -xJf a.tar.xz {member}',
            f'echo "{pin["sha256"]}  "{member} | sha256sum -c --quiet -',
        ])
        steps.append(f'({job}) & pid{n}=$!')
        error = shlex.quote(f"Could not fetch and verify ptxas {version}")
        waits.append(f'wait "$pid{n}" || {{ echo {error} >&2; failed=1; }}')
        install.append(f'mkdir -p {out} && install -m 0555 "$T/{n}/"{member} {out}/ptxas')
    return "; ".join([*steps, *waits, " && ".join(install)])


def _page_asset(path) -> bool:
    """Assets read by the browser, independent of scheduler and example builds."""
    path = Path(path)
    return (_has_prefix(path.as_posix(), ("studio/kernelscope/webui", "sass-isa/viewer/gallery",
                                         "sass-isa/viewer/app", "sass-isa/viewer/atlas",
                                         "sass-isa/viewer/categories"))
            or (path.parent.as_posix() == "sass-isa/viewer"
                and path.suffix in {".css", ".js", ".mjs", ".html"}))


def _outside_pages(path) -> bool:
    # Modal prunes a directory as soon as its name is ignored.
    return (Path(path).as_posix() not in {"studio", "studio/kernelscope", "sass-isa", "sass-isa/viewer"}
            and not _page_asset(path))


def _image(*, separate_pages=True):
    a = _app()
    shared = a._modal_shared()
    bins = a._bins()
    # CUDA 13.5's compilers and readers from NVIDIA's wheels and Nsight Compute's command-line profiler
    # from NVIDIA's archive, on plain Ubuntu, as KernelBox's images have them
    img = shared._add_cuda_toolkit_slim(
        a.modal.Image.from_registry(a.SLIM_BASE_IMAGE, add_python="3.12").apt_install("build-essential"))
    # Nsight Compute's download needs the CA certificates
    img = shared._add_nsight_compute(
        img.apt_install("ripgrep", "zstd", "rsync", "sqlite3", "curl", "ca-certificates", "xz-utils"))
    # once curl is in, and before the requirements and every step that runs the image's Python
    img = img.run_commands(a._python_command())
    img = (img.run_commands(a._import_ptxas_command())
           .env({"KSCOPE_IMPORT_PTXAS_DIR": a.IMPORT_PTXAS})
           .uv_pip_install(*a._requirements(), uv_version="0.13.5"))
    fast = a.PACKAGE == "fast"
    if fast:
        img = (img.run_function(a._drop_nsight_compute, kwargs={"spec": a.NO_NCU_SPEC})
               .run_function(a._diet, kwargs={"spec": a.DIET_SPEC}))
    keep = a._package_schema_arches() if fast else ()
    links = a._inner_links() if fast else []
    ignore = lambda top: lambda p: (a._repo_ignore(Path(top) / p)            # noqa: E731
                                    or (separate_pages and _page_asset(Path(top) / p))
                                    or (fast and a._fast_ignore((Path(top) / p).as_posix(), keep)))
    rest_ignore = lambda p: (a._repo_ignore(p) or a._added_early(p)          # noqa: E731
                             or a._not_hosted(p)
                             or (separate_pages and _page_asset(p))
                             or (fast and a._fast_repo_cut(Path(p).as_posix()) is not None))
    img = img.add_local_dir(str(a.REPO), a.R, copy=True, ignore=_studio_native_files(a))
    for name, p in bins.items():
        img = img.add_local_file(str(p), f"{a.BIN}/{name}", copy=True)
    img = (img.run_commands(f"chmod 755 {a.BIN}/*")
           .add_local_dir(str(a.REPO.parent / "kernelgod-data/kbox_bundle"), a.STALL, copy=True)
           .add_local_dir(str(a.REPO / "sass-isa"), f"{a.R}/sass-isa", copy=True, ignore=ignore("sass-isa"))
           .add_local_dir(str(a.REPO / "core"), f"{a.R}/core", copy=True, ignore=ignore("core")))
    if links:
        img = img.run_commands(a._link_command(links))
    img = (img.run_commands(a._compile("sass-isa", "core"))
           .add_local_file(str(a.HERE / "warm.py"), f"{a.R}/studio/cloud/warm.py", copy=True)
           .env({k: v for k, v in a._ENV.items() if k not in a._DEPLOYMENT_ENV})
           .run_commands(f"python {a.R}/sass-isa/tools/stall/bundle_pins.py " f"--check --stamp --data-dir {a.STALL}")
           .run_function(a._bake_caches, kwargs={"jobs": 8, "verify": True}, cpu=8.0, memory=28672)
           .add_local_file(str(a.REPO / "DISTRIBUTION.json"), f"{a.R}/DISTRIBUTION.json", copy=True)
           .add_local_dir(str(a.REPO), a.R, copy=True, ignore=rest_ignore)
           # cuda-edit is built from cudaparsers, whose Apache 2.0 licence goes beside it (the repo layer above
           # carries the same file at cudaparsers/LICENSE, over libcudaparsers_ffi.so); here, after the layer that
           # changes on every commit, so it rebuilds nothing more
           .add_local_file(str(a.REPO / "cudaparsers/LICENSE"), f"{a.BIN}/cuda-edit.LICENSE", copy=True)
           .run_commands(a._pylink_command(),
                         a._compile("studio", "torchgraph"),
                         a._native_libs_check_command(),
                         "python -m lineinfo_split.inline_sass.reference_file")
           .run_function(_build_gallery, args=(a.R, a.SEED_DIR, a.SEED_ARCH, a.CPU_ONLY), cpu=4.0, memory=16384))
    # A page edit must not invalidate the caches above. Keep the table and
    # pipeline inputs under viewer/ early, and apply the usual file limits
    # to both copies. The identity bake sees the entire runtime.
    if separate_pages:
        img = img.add_local_dir(str(a.REPO), a.R, copy=True,
                                ignore=lambda p: _outside_pages(p) or a._repo_ignore(p) or a._not_hosted(p))
    img = (img
           # Identity bake must run after every layer that changes an input it hashes.
           .add_local_file(str(a.REPO / "INSTALLER.json"), f"{a.R}/INSTALLER.json", copy=True)
           # after the last copy of core/, since a binary older than its source is not used
           .run_commands(f"bash {a.R}/core/native/nvdisasm_forkserver/build.sh")
           .run_commands(f"python -m lineinfo_split.serve.page_assets {a.R}/studio/kernelscope/webui",
                         shared.identity_bake_command(a.IDENTITY_BAKED)))
    # Last, so a new build time rebuilds one ENV layer and nothing under it.
    return img.env({**{k: a._ENV[k] for k in a._DEPLOYMENT_ENV}, **a._build_stamp(),
                    "KBOX_IDENTITY_BAKED": a.IDENTITY_BAKED, "KBOX_IDENTITY_WATCH": "sealed", "KG_STUDIO_SEED_ARCH": a.SEED_ARCH})


@functools.cache
def _build_stamp() -> dict:
    """The build stamp (release_stamp.py), made once per process: a publish run calls _image()
    twice (at the import and in publish_images.py:_load_studio), and both must be the image it builds."""
    import release_stamp
    stamp = release_stamp.build_stamp(_app().REPO)
    why = release_stamp.name_problem(os.environ)
    print(f"[studio] build stamp: {stamp}" + (f" ({why})" if why else "")
          + ("" if release_stamp.SHA_ENV in stamp else
             f" (no {release_stamp.SHA_ENV}: the tree has tracked changes or no commit)"), flush=True)
    return stamp


def _seed_argv(out: str) -> list:
    """`lineinfo_split.cli pipeline`'s arguments for the example kernels into `out`."""
    a = _app()
    return [*(f"tests/kernels/{k}.cu" for k in a.SEED_KERNELS), "--arch", a.SEED_ARCH, "--out", out]


def _build_gallery(root, output, arch, cpu_only):
    """Prepare a checked gallery without carrying the build machine's home into the image."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile

    data, work = Path(output, "data"), Path(output, "work")
    for directory in (data, work):
        directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as home:
        env = dict(os.environ, HOME=home, TMPDIR=home, KBOX_MCP_OFFLINE="1")
        for key in ("KBOX_MCP_URL", "KBOX_MCP_TOKEN", "KBOX_MCP_BOUNDARY", "KG_CPU_ONLY"):
            env.pop(key, None)
        if cpu_only:
            env["KG_CPU_ONLY"] = "1"
        subprocess.run([sys.executable, "scripts/install_examples.py", str(data), str(work), arch, "image"],
                       cwd=root, env=env, check=True)
    if not (data / "format.json").stat().st_size:
        raise RuntimeError("The gallery did not produce a project store.")


def state_is_fresh(state: str) -> bool:
    """The state was never seeded (persist.fresh: it has no layout stamp), so a store its user
    emptied is never seeded again."""
    import persist
    return persist.fresh(state)


def copy_seed(seed: str, dest: str) -> list:
    done = []
    for d, ds, fs in os.walk(seed):
        ds.sort()
        for f in sorted(fs):
            src = os.path.join(d, f)
            rel = os.path.relpath(src, seed)
            dst = os.path.join(dest, rel)
            if os.path.lexists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            done.append(rel)
    return done


def _deploy_stamp() -> dict:
    """The deploy stamp (release_stamp.py), made where `modal deploy` runs and never in a
    container: Modal gives a container no deploy time of its own."""
    if not _app().modal.is_local():
        return {}
    import release_stamp
    stamp = release_stamp.deploy_stamp(release_stamp.modal_environment())
    why = release_stamp.name_problem(os.environ)
    print(f"[studio] deploy stamp: {stamp}" + (f" ({why})" if why else ""), flush=True)
    return stamp


def _studio_image():
    a = _app()
    from kernelbox import _modal_prebuilt
    switch = os.environ.get("KG_STUDIO_IMAGE", "").strip()
    if not switch:
        return _modal_prebuilt.publish_export("studio", a._image())
    import studio_prebuilt as prebuilt
    if switch != "1":
        raise SystemExit(f"KG_STUDIO_IMAGE={switch!r}: set it to 1 to deploy the release record "
                         f"({prebuilt.record_rel(a.PACKAGE_NAMED)}); an image named by hand is not trusted")
    if a.ARCHES != a.DEFAULT_ARCHES:
        raise SystemExit(f"KG_STUDIO_IMAGE=1 deploys {a.DEFAULT_ARCHES} (the {a.PACKAGE} package); "
                         f"KG_STUDIO_ARCHES={a.ARCHES} needs a build (unset KG_STUDIO_IMAGE)")
    try:
        record = prebuilt.load(a.REPO, a.PACKAGE_NAMED)
    except prebuilt.PrebuiltError as exc:
        raise SystemExit(str(exc)) from None
    secret_name = os.environ.get("KG_STUDIO_REGISTRY_SECRET") or record["secret"]
    print(f"[studio] pulling {record['image']} ({a.PACKAGE} package, release "
          f"{record['commit'][:12]}" + (f", secret {secret_name})" if secret_name else ", public)"), flush=True)
    return _modal_prebuilt.pull(record["image"], secret_name, record["restore"])


def _format_offer_line(rep: dict) -> str:
    if "error" in rep:
        return f"could not offer them ({rep['error']})"
    if rep.get("refused"):
        return f"refused: {rep['refused']}"
    if rep.get("skipped") and not (rep.get("repaired") or rep.get("repair_failed")
                                   or rep.get("repair_skipped") or rep.get("reseeded")
                                   or rep.get("not_reseeded")):
        return rep["skipped"]
    parts = (
        ("installed", rep.get("installed")),
        ("replaced", [f"{n} with the newer shipped version (your earlier copy is kept; to go "
                      f"back: tutorial_offer {{\"restore\": \"{n}\", \"dry_run\": true}} "
                      "first, then without dry_run)"
                      for n in sorted(rep.get("upgraded") or {})]),
        ("left", sorted(rep.get("not_upgraded") or {})),
        ("could not replace", rep.get("upgrade_failed")),
        ("could not undo the failed replace of", rep.get("undo_failed")),
        ("restored the recorded captures of", rep.get("repaired")),
        ("seeded its own arch's recording into", [
            f"{n} (a newer one)" if v.get("newer") else f"{n} (it showed {v.get('from')}'s)"
            for n, v in sorted((rep.get("reseeded") or {}).items()) if isinstance(v, dict)]),
        ("kept the earlier recording of the edited", sorted(rep.get("not_reseeded") or {})),
        ("kept the user's", sorted(rep.get("taken") or {})),
        ("offered before", rep.get("offered_before")), ("failed", rep.get("failed")),
        ("could not repair", rep.get("repair_failed")),
        ("repair", rep.get("repair_skipped")),
    )
    return "; ".join(f"{k} {', '.join(map(str, v)) if isinstance(v, list) else v}" for k, v in parts if v) \
        or rep.get("skipped") or "none to add"


class _AppImageMixin:
    """Start-up seeding and tutorial offer methods for app.Deployment."""

    OFFER_HOLD_MAX_S = 1900.0       # the start-up offer's time limit, and its hold's
    OFFER_COUNT_TRIES = 5           # writes of an offer's outcome to its count ...
    OFFER_COUNT_RETRY_S = 2.0       # ... this far apart

    def seed_examples(self) -> None:
        a = _app()
        if not a.state_is_fresh(a.STATE):
            return
        if os.path.isdir(a.SEED_DIR):
            t = time.time()
            n = len(a.copy_seed(a.SEED_DIR, a.STATE))
            self.boot["seed"] = {"files": n, "s": round(time.time() - t, 3)}
            return
        a.subprocess.run([sys.executable, "-m", "lineinfo_split.cli", "pipeline", *a._seed_argv(f"{a.STATE}/data")],
                         cwd=f"{a.R}/studio/kernelscope", env=dict(os.environ),
                         capture_output=True, timeout=900)

    def offer_tutorials(self) -> dict:
        a = _app()
        t = time.time()
        pred = (self.restart or {}).get("predecessor")
        digest = a.tutorial_set() or "unknown"
        image = os.environ.get("KSCOPE_BUILT_AT") or "unknown"
        tries = 0
        if not a.took_tutorials(a.STATE):
            # A new workspace starts with the gallery, and New kernel offers every tutorial, so
            # only a workspace that took the tutorial set before gets its updates at the start.
            why = ("not offered: this workspace never took the tutorial set; New kernel offers "
                   "every tutorial")
        elif pred and not pred.get("released"):
            # Killed under its offer, it may have left Modal's minimum at one: offering again
            # now could loop kill and restart before the cut-off count reaches the saved copy.
            why = ("not offered at this start: the previous container did not release its data "
                   "lease (it was killed, or its final save could not run), and its offer may "
                   "have stopped it; the next start offers them")
        else:
            # the attempt is counted before the offer is posted, where a kill cannot lose
            # it. Only an offer that never got the serve's answer (its container stopped, or its
            # time limit ran out) keeps its count. A new tutorial set or a new image (the build
            # stamp's time) starts a fresh count, so a fix release always tries again.
            try:
                got = a.state.get(a.OFFER_TRIES_KEY)
                tries = (int(got.get("n") or 0) if isinstance(got, dict) and got.get("set") == digest
                         and got.get("image") == image else 0)
                if tries >= a.OFFER_MAX_TRIES:
                    why = (f"not offered at this start: the last {tries} start-up offers of this "
                           f"tutorial set ({digest[:12]}) in this image (built {image}) each ended "
                           "with no answer from the serve (the container stopped under the offer, "
                           "or the offer ran out its time), so this image no longer offers them, nor "
                           "repairs them, when it starts; the next release offers again, and "
                           "tutorial_offer still offers by hand")
                else:
                    a.state.put(a.OFFER_TRIES_KEY,
                                {"set": digest, "image": image, "n": tries + 1, "at": t})
                    why = None
            except Exception as exc:                   # noqa: BLE001 — uncounted, it is not posted
                why = (f"not offered at this start: its attempt could not be counted in the state "
                       f"Dict ({type(exc).__name__}: {exc}"[:300] + "), and an offer that stopped "
                       "its container would leave no count; the next start tries again")
        if why:
            print(f"[studio] tutorials: {why}", flush=True)
            self.boot["tutorials"] = {"state": "done", "s": 0.0, "skipped": why}
            return {"skipped": why}
        self.boot["tutorials"] = {"state": "offering", "since": round(t - self.boot["t0"], 1)}
        # Modal's window counts the request that woke this container, not the offer, and a
        # cut-off offer counts toward the serve's MAX_ATTEMPTS: job_hold holds the container
        # while the offer runs, and the guard leaves the hold alone until OFFER_HOLD_KEY's time.
        self._offer_since, untold = t, None
        if a.GUARD_SCHEDULED:
            try:
                a.state.put(a.OFFER_HOLD_KEY, t + self.OFFER_HOLD_MAX_S)
            except Exception as exc:               # noqa: BLE001 — the guard may drop it then
                untold = f"{type(exc).__name__}: {exc}"[:200]
        self._request_seq += 1         # an op of the serve's like a request's: the loop sees it run
        ts = str(int(t))
        req = a.urllib.request.Request(
            "http://127.0.0.1:8321/api/tutorial_offer", method="POST",
            # sources_only: a state restored from the Volume, seeded before the hosted tutorials
            # went sources only, records it here, so it seeds no recording again
            data=json.dumps({"arch": a.TUTORIAL_ARCH, "sources_only": True}).encode(),
            headers={"Content-Type": "application/json", "X-KScope-Actor": "owner",
                     "X-KScope-Actor-Ts": ts,
                     "X-KScope-Actor-Sig": hmac.new(self.actor_key, f"{ts}\nowner".encode(),
                                                    "sha256").hexdigest()})
        timed_out = False
        try:
            with a.urllib.request.urlopen(req, timeout=self.OFFER_HOLD_MAX_S) as r:
                rep = json.loads(r.read())
        except Exception as exc:                   # noqa: BLE001 — one line, no retry
            rep = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            timed_out = a._offer_timed_out(exc)
        finally:
            self._offer_since = None               # the loop lets the hold go
            if a.GUARD_SCHEDULED and untold is None:
                try:
                    a.state.pop(a.OFFER_HOLD_KEY, None)
                except Exception:                  # noqa: BLE001 — it runs out on its own
                    pass
        if not rep.get("ok", True) and "error" in rep:
            rep = {"error": str(rep["error"])[:300]}
        # The container lived to see the end: a timed-out offer keeps its count, an answer
        # clears the count, and an offer that failed at once is no kill (its count is taken back).
        uncounted = None
        for left in range(self.OFFER_COUNT_TRIES - 1, -1, -1) if not timed_out else ():
            try:   # a count left one high could block an answered set: a failure is retried
                if "error" in rep and tries:
                    a.state.put(a.OFFER_TRIES_KEY,
                                {"set": digest, "image": image, "n": tries, "at": t})
                else:
                    a.state.pop(a.OFFER_TRIES_KEY, None)
                uncounted = None
                break
            except Exception as exc:               # noqa: BLE001 — the next release counts afresh
                uncounted = f"{type(exc).__name__}: {exc}"[:200]
                if left:
                    time.sleep(self.OFFER_COUNT_RETRY_S)
        s = round(time.time() - t, 1)
        line = _format_offer_line(rep)
        if untold:
            line += f"; the guard could not be told of the offer ({untold})"
        if timed_out:
            line += (f"; counted as start-up offer {tries + 1} of {a.OFFER_MAX_TRIES} of this "
                     "tutorial set that got no answer")
        if uncounted:
            line += f"; its count in the state Dict could not be updated ({uncounted})"
        print(f"[studio] tutorials: {line} ({s} s)", flush=True)
        self.boot["tutorials"] = {
            "state": "error" if "error" in rep else "done", "s": s,
            **{k: rep[k] for k in ("installed", "upgraded", "not_upgraded", "upgrade_failed", "undo_failed",
                                   "repaired", "reseeded", "not_reseeded", "failed", "repair_failed",
                                   "repair_skipped", "skipped", "refused", "error") if rep.get(k)}}
        if not ("error" in rep or rep.get("refused")
                or (rep.get("skipped") and not (rep.get("repaired") or rep.get("reseeded")
                                                or rep.get("repair_failed")))):
            self.mark_dirty()                      # the record or the files changed: the next sync keeps them
        return rep


__all__ = (
    "FAST_REPO_UNUSED", "FAST_REPO_KEEP", "_requirements", "_added_early", "_not_hosted",
    "_bins", "_package_schema_arches", "_fast_repo_cut", "_fast_ignore", "_inner_links", "_link_command",
    "tutorials_now", "tutorial_set", "took_tutorials", "_offer_timed_out",
    "_python_command", "_native_libs_check_command", "_pylink_command",
    "_import_ptxas_command",
    "_image", "_build_stamp", "_seed_argv", "state_is_fresh",
    "copy_seed", "_deploy_stamp", "_studio_image")
