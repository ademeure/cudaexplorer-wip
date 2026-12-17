"""Deploy built images by default; KBOX_PREBUILT_IMAGES=1 pulls a tracked kbox-images@1 record's
digests. A record needs every image, zero differences on every CHECKS member, matching pins and
base graph, and a clean release-equivalent tree (or a marked installer); tags and external
records are never trusted, and content-changing knobs rebuild the image.

A published image may carry no NVIDIA file. Its entry then says ``"restore": true``, and the
pull adds one layer that fetches NVIDIA's parts (and PyTorch) from their own downloads, each file
checked against the build's sha256 (scripts/nvidia_parts.py). A release run sets PUBLISH_ENV,
which puts the export step on every image it builds (scripts/publish_images.py)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from rsi_core.release_records import RELEASE_RECORDS, git_tree, is_release_record, tree_digest  # noqa: F401

# ``1`` deploys the tracked release record's images; unset or empty builds every image.
ENV = "KBOX_PREBUILT_IMAGES"
SCHEMA = "kbox-images@1"
DEFAULT_SECRET = "cudaexplorer-registry"   # a record's "secret": null pulls a public image
# The keys Modal's registry pull reads from that Secret.
REGISTRY_KEYS = ("REGISTRY_USERNAME", "REGISTRY_PASSWORD")
# The deploy images, by label (``modal_manifest.deploy_images``).
LABELS = ("gpu", "cpu-nvrtc", "mcp")
# run_harness's full-torch image, which exists only beside the stubbed GPU image
# (KBOX_GPU_TORCH_STUBS=1). A record may carry it; without it that image builds.
OPTIONAL_LABELS = ("gpu-full",)
# The image whose base switches an optional label shares.
BASE_OF = {"gpu-full": "gpu"}
# The layer a pulled image with "restore": true gets: NVIDIA's parts, fetched and checked.
RESTORE_COMMAND = "python3 /opt/cudaexplorer-nvidia/nvidia_parts.py restore"
# Written only by the release runner; this one is for a deploy without ``KBOX_PACKAGE``.
RECORD_REL = "studio/kernelbox/release/kbox-images.json"


def record_rel(environ=None) -> str:
    """Select this package's tracked record; invalid KBOX_PACKAGE refuses."""
    from kernelbox import release_package
    pkg = release_package.package(environ)
    return RECORD_REL if not pkg else RECORD_REL[:-len(".json")] + f".{pkg}.json"


def record_rels() -> tuple:
    """Every KernelBox record path: the unsuffixed one and each package's."""
    from kernelbox import release_package
    return (RECORD_REL,) + tuple(record_rel({"KBOX_PACKAGE": p}) for p in release_package.PACKAGES)


def package_env(package: str) -> dict:
    """Default environment for the recorded package, without operator overrides."""
    return {"KBOX_PACKAGE": package} if package else {}
# The installer image's root marker (build_installer.py).
INSTALLER_MARKER = "INSTALLER.json"
BUNDLE_PINS_REL = "sass-isa/tools/stall/bundle_pins.json"
# Release checks of a published image against its build, each recorded as a zero count: the file
# listing of the pulled and restored image against the build's, its config Env against the build
# step's environment, its platform, and a positive control that the listing check sees a change
# (scripts/publish_images.py verify).
CHECKS = ("listing", "config_env", "platform", "control")


def _switch() -> str:
    return (os.environ.get("KBOX_PREBUILT_IMAGES") or "").strip()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


class PrebuiltError(RuntimeError):
    """The release record cannot be used as it stands."""


_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_TOOLKIT = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_COMPONENT = re.compile(r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*")
# A registry host: dot-separated labels and an optional port.
_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_DOMAIN = re.compile(rf"{_LABEL}(?:\.{_LABEL})*(?::[0-9]+)?")


def check_ref(ref) -> str:
    """``ref`` when it names an image by digest (``<registry>/<path>@sha256:<64 hex>``), else
    :class:`PrebuiltError`. A tag, alone or beside a digest, is refused: tags move."""
    if not isinstance(ref, str) or not ref or ref != ref.strip() or any(
            c.isspace() for c in ref):
        raise PrebuiltError(f"image ref {ref!r} is not a non-empty string without spaces")
    name, at, digest = ref.partition("@")
    if not at:
        raise PrebuiltError(f"image ref {ref!r} has no @sha256 digest: a tag can move, "
                            "pull only by digest")
    if not _DIGEST.fullmatch(digest):
        raise PrebuiltError(f"image ref {ref!r}: {digest!r} is not sha256:<64 lowercase hex>")
    parts = name.split("/")
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        if not _DOMAIN.fullmatch(parts[0]):
            raise PrebuiltError(f"image ref {ref!r}: {parts[0]!r} is not a registry host")
        parts = parts[1:]
    if ":" in parts[-1]:
        raise PrebuiltError(f"image ref {ref!r} carries a tag "
                            f"({parts[-1].partition(':')[2]!r}): pull only by digest")
    bad = [p for p in parts if not _COMPONENT.fullmatch(p)]
    if bad:
        raise PrebuiltError(f"image ref {ref!r}: {bad[0]!r} is not a repository path component")
    return ref


def parse_record(data) -> dict:
    """Validate the versioned release record, digest refs, pins and zero check counts."""
    if not isinstance(data, dict):
        raise PrebuiltError(f"the record is a {type(data).__name__}, not an object")
    probs = []
    if data.get("schema") != SCHEMA:
        probs.append(f"schema is {data.get('schema')!r}, not {SCHEMA!r}")
    commit = data.get("commit")
    if not (isinstance(commit, str) and _HEX40.fullmatch(commit)):
        probs.append(f"commit {commit!r} is not a 40-hex git commit")
    tree = data.get("tree_sha256")
    if not (isinstance(tree, str) and _HEX64.fullmatch(tree)):
        probs.append(f"tree_sha256 {tree!r} is not 64 hex: the release's files are not named")
    secret = data.get("secret", DEFAULT_SECRET)
    if not (secret is None or (isinstance(secret, str) and secret.strip())):
        probs.append(f"secret {secret!r} is not a Modal Secret name or null (a public image)")
    pins = data.get("pins")
    if not (isinstance(pins, dict) and isinstance(pins.get("modal_bins"), dict)
            and isinstance(pins.get("bundle_pins_sha256"), str)
            and _HEX64.fullmatch(pins["bundle_pins_sha256"])):
        probs.append("pins is not {\"modal_bins\": {...}, \"bundle_pins_sha256\": <64 hex>}")
        pins = None
    images = data.get("images")
    out = {}
    if not isinstance(images, dict):
        probs.append("images is not an object")
        images = {}
    for label in sorted(set(images) - set(LABELS + OPTIONAL_LABELS)):
        probs.append(f"images: {label!r} is not a deploy image ({', '.join(LABELS + OPTIONAL_LABELS)})")
    for label in LABELS + OPTIONAL_LABELS:
        ent = images.get(label)
        if ent is None and label in OPTIONAL_LABELS:
            continue
        if not isinstance(ent, dict):
            probs.append(f"images.{label} is missing: the runner publishes every deploy image")
            continue
        try:
            ref = check_ref(ent.get("ref"))
        except PrebuiltError as exc:
            probs.append(f"images.{label}: {exc}")
            continue
        man = ent.get("manifest_sha256")
        if not (isinstance(man, str) and _HEX64.fullmatch(man)):
            probs.append(f"images.{label}.manifest_sha256 {man!r} is not 64 hex: "
                         "no release check passed for it")
            continue
        checks = ent.get("checks")
        if not isinstance(checks, dict):
            probs.append(f"images.{label}.checks is missing: the runner's evidence")
            continue
        bad = [f"{c}={checks.get(c)!r}" for c in CHECKS
               if not (type(checks.get(c)) is int and checks.get(c) == 0)]
        if bad:
            probs.append(f"images.{label}.checks: {', '.join(bad)} (each check must have "
                         "run and found 0 differences)")
            continue
        bases = ent.get("bases")
        if not (isinstance(bases, dict) and isinstance(bases.get("base"), str)
                and bases["base"].strip() and isinstance(bases.get("switches"), dict)
                and all(isinstance(k, str) and isinstance(v, str)
                        for k, v in bases["switches"].items())):
            probs.append(f"images.{label}.bases is not {{\"base\": <FROM ref>, \"switches\": "
                         "{NAME: value}}: the base graph the image was built on")
            continue
        toolkit = ent.get("toolkit")
        if not (isinstance(toolkit, str) and _TOOLKIT.fullmatch(toolkit)):
            probs.append(f"images.{label}.toolkit {toolkit!r} is not a CUDA toolkit version "
                         "(the one the image's tools reported)")
            continue
        restore = ent.get("restore")           # never guessed: an unrestored image has no CUDA
        if restore is not True:
            probs.append(f"images.{label}.restore is {restore!r}, not true")
            continue
        out[label] = {"ref": ref, "manifest_sha256": man, "checks": dict(checks),
                      "bases": {"base": bases["base"], "switches": dict(bases["switches"])},
                      "toolkit": toolkit, "restore": restore}
    if len({entry["ref"] for entry in out.values()}) < len(out):
        probs.append("two images have the same ref: each is a different image")
    if "gpu" in out and "gpu-full" not in out:
        probs.append("images.gpu-full is missing: run_harness needs it beside the published GPU image")
    if probs:
        raise PrebuiltError("the release record is not usable:\n  " + "\n  ".join(probs))
    return {"commit": commit, "tree_sha256": tree, "secret": secret, "pins": pins, "images": out}


def _parse_record_bytes(path, raw):
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise PrebuiltError(f"cannot read the release record {path}: {exc}") from None
    try:
        return parse_record(data)
    except PrebuiltError as exc:
        raise PrebuiltError(f"{path}: {exc}") from None


def load_record(path) -> dict:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise PrebuiltError(f"cannot read the release record {path}: {exc}") from None
    return _parse_record_bytes(path, raw)


def _git(root, *args, check=True):
    # Without GIT_*: an inherited GIT_DIR or GIT_WORK_TREE would answer for another checkout.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          check=check, timeout=120, env=env)


def tree_problems(root, record, rel=None) -> list:
    """Why ``root`` is not the release's tree, or []. A checkout's files must match the record's
    tree digest (rsi_core.release_records.tree_digest), whatever its history; an installer's
    INSTALLER.json must name the release that deploy.py matched the same way."""
    root = Path(root)
    rel = rel or record_rel()
    if (root / ".git").exists():
        try:
            top = _git(root, "rev-parse", "--show-toplevel").stdout.strip()
            dirty = _git(root, "status", "--porcelain", "--untracked-files=all").stdout
            tracked = _git(root, "ls-files", "--error-unmatch", rel, check=False)
            same = tree_digest(git_tree(root)) == record["tree_sha256"]
        except (OSError, subprocess.SubprocessError) as exc:
            return [f"git cannot read the checkout at {root} ({exc})"]
        if Path(top).resolve() != root.resolve():
            return [f"this package's tree {root} is not its checkout's root {top}"]
        probs = []
        lines = dirty.splitlines()
        if lines:
            probs.append(f"the checkout is not clean ({len(lines)} path(s), untracked "
                         f"included: {', '.join(ln[3:] for ln in lines[:3])}"
                         f"{', ...' if len(lines) > 3 else ''})")
        if tracked.returncode != 0:
            probs.append(f"the record {rel} is not tracked: only the release "
                         "runner's committed record is trusted")
        if not same:
            probs.append(f"this tree is not the release's: its files differ from release "
                         f"{record['commit'][:12]} beyond the release records")
        return probs
    marker = root / INSTALLER_MARKER
    if not marker.is_file():
        return [f"{root} has no .git and no {INSTALLER_MARKER}: neither a checkout nor "
                "an installer image, so nothing says this tree is the release's"]
    try:
        info = json.loads(marker.read_text())
    except (OSError, ValueError) as exc:
        return [f"cannot read {marker}: {exc}"]
    rc = info.get("release_commit") if isinstance(info, dict) else None
    if not (isinstance(rc, str) and _HEX40.fullmatch(rc)):
        return [f"{marker} names no 40-hex release_commit: only a slim installer "
                "(build_installer --slim), whose tree was verified equal to the release "
                "commit, unlocks the release's images; the build-here installer's bare "
                "'commit' does not"]
    if rc != record["commit"]:
        return [f"{marker}: its release_commit {rc[:12]} is not the record's commit "
                f"{record['commit'][:12]}: this installer is not the release's tree"]
    if info.get("release_tree") != record["tree_sha256"]:
        return [f"{marker}: its release_tree is not the record's tree digest "
                f"{record['tree_sha256'][:12]}: this installer is not the release's tree"]
    return []


def pin_problems(root, record) -> list:
    """Where the record's pins differ from this deploy's: each binary's sha256 against the manifest the
    deploy fetched (kernelbox.release_bins), and the bundle pins against this tree's. A slim installer
    image (build_installer.py --slim) ships no binaries and pulls every image, so without a manifest
    there the record's pins stand: tree_problems has tied the tree to the record's release."""
    from kernelbox import modal_bins, release_bins
    probs = []
    try:
        have = release_bins.manifest_shas()
    except modal_bins.ModalBinsError as exc:
        have = None
        if (Path(root) / ".git").exists():
            probs.append(f"the fetched binaries' manifest cannot be read: {'; '.join(exc.problems)}")
    got = {name: pin.get("sha256") if isinstance(pin, dict) else None
           for name, pin in record["pins"]["modal_bins"].items()}
    if have is not None and got != have:
        probs.append("the record's modal_bins pins are not the sha256s of the binaries this deploy "
                     "fetched (their manifest)")
    try:
        have = hashlib.sha256((Path(root) / BUNDLE_PINS_REL).read_bytes()).hexdigest()
    except OSError as exc:
        return probs + [f"cannot read {BUNDLE_PINS_REL}: {exc}"]
    if have != record["pins"]["bundle_pins_sha256"]:
        probs.append(f"the record's bundle pins are {record['pins']['bundle_pins_sha256'][:12]}, "
                     f"this tree's {BUNDLE_PINS_REL} is {have[:12]}")
    return probs


_PLAN: dict = {}
# ``{label: {"action": "pull" | "build", "ref", "why"}}`` per :func:`image` call.
DECISIONS: dict = {}
_BUILT: dict = {}
# Knobs making ``label``'s image non-default; a release refuses to record under any.
KNOBS: dict = {}


def toolkit_pin() -> str:
    """The CUDA toolkit version this tree pins (``kerneltools.cuda_toolchain.TOOLKIT_VERSION``)."""
    from kerneltools import cuda_toolchain
    return cuda_toolchain.TOOLKIT_VERSION


def _numeric(version: str) -> tuple:
    from kerneltools import cuda_toolchain
    return cuda_toolchain.numeric_version(version)


def bases_problems(record, package: str = "") -> list:
    """Require every recorded base graph to match this tree's package defaults."""
    from kernelbox import modal_shared
    probs = []
    pin = toolkit_pin()
    for label in sorted(record["images"]):
        ent = record["images"][label]
        want = modal_shared.image_bases(BASE_OF.get(label, label), package_env(package))
        if ent["bases"] != want:
            probs.append(f"{label}: the release was built on {_bases_text(ent['bases'])}, but "
                         f"this tree builds {_bases_text(want)} by default"
                         + (f" for KBOX_PACKAGE={package}" if package else ""))
        if _numeric(ent["toolkit"]) != _numeric(pin):
            probs.append(f"{label}: the release's tools are CUDA {ent['toolkit']}, this tree "
                         f"pins {pin}")
    return probs


def _bases_text(bases) -> str:
    sw = ", ".join(f"{k}={v}" for k, v in sorted(bases["switches"].items()))
    return f"{bases['base']} ({sw})" if sw else bases["base"]


def bases_blockers(label, recorded, environ=None) -> tuple:
    """Build this label when operator switches differ from its recorded base graph."""
    from kernelbox import modal_shared
    got = modal_shared.image_bases(BASE_OF.get(label, label), environ)
    if got == recorded:
        return ()
    return (f"{label}: this deploy's switches build {_bases_text(got)}, the release is "
            f"{_bases_text(recorded)}",)


def _record_state(root, rel=None) -> tuple:
    """Read and parse the same tracked record bytes; missing record selects build mode."""
    rel = rel or record_rel()
    path = Path(root) / rel
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None, None  # no release recorded: build mode
    except OSError as exc:
        raise PrebuiltError(f"{ENV}=1 deploys the release record {rel}, and it "
                            f"cannot be read ({exc}); unset {ENV} to build") from None
    return _parse_record_bytes(path, raw), raw


def plan() -> dict:
    """Memoized switch/package selection; changing package after choosing images refuses."""
    from kernelbox import release_package
    switch = _switch()
    try:
        pkg = release_package.package()
    except ValueError as exc:
        raise PrebuiltError(str(exc)) from None
    rel = record_rel({"KBOX_PACKAGE": pkg})
    previous = _PLAN.get(switch)
    if previous is not None:
        if previous["rel"] == rel:
            return previous
        if DECISIONS or _BUILT:
            raise PrebuiltError(f"KBOX_PACKAGE changed since the images were chosen (they are "
                                f"{previous['rel']}'s, the environment now names {rel}); "
                                "deploy again")
    out = {"switch": switch, "root": None, "record": None, "raw": None,
           "rel": rel, "package": pkg}
    if switch:
        if switch != "1":
            raise PrebuiltError(f"{ENV}={switch!r}: set it to 1 to deploy the tracked release "
                                f"record ({rel}); a record elsewhere is not trusted")
        root = repo_root()
        record, raw = _record_state(root, rel)
        if record is None:
            _say(f"{ENV}=1 but {rel} does not exist (no release has been recorded for "
                 f"this tree{f' and KBOX_PACKAGE={pkg}' if pkg else ''}): no release record, "
                 "building every image")
        else:
            probs = (tree_problems(root, record, rel) + pin_problems(root, record)
                     + bases_problems(record, pkg))
            if probs:
                raise PrebuiltError("the release's images cannot be deployed from this tree "
                                    f"(unset {ENV} to build them):\n  " + "\n  ".join(probs))
        out.update(root=root, record=record, raw=raw)
    _PLAN.clear()
    _PLAN[switch] = out
    return out


def reset() -> None:
    _BASES.clear()
    _FUNCTION_ENV.clear()
    _LAYER_ENV.clear()
    _PLAN.clear()
    DECISIONS.clear()
    _BUILT.clear()
    _UNSTAMPED.clear()
    KNOBS.clear()
    _COMMIT_ENV.clear()


_BASES: dict = {}


def built_bases() -> dict:
    """The base graph each image was defined with, not what the environment says now."""
    return {k: json.loads(json.dumps(v)) for k, v in _BASES.items()}


def bases_drift(label) -> list:
    """Why ``label``'s image no longer matches the environment (a switch exported after import)."""
    from kernelbox import modal_shared
    was, now = _BASES.get(label), modal_shared.image_bases(BASE_OF.get(label, label))
    if was is None:
        return [f"{label}: its image was never defined in this process"]
    if was == now:
        return []
    return [f"{label}: defined as {_bases_text(was)}, but the environment now builds "
            f"{_bases_text(now)} (a switch changed after the images were defined)"]


def built_images() -> dict:
    """Images built before per-deploy environment attachment; these are the release artifacts."""
    return dict(_BUILT)


#: The router's server_status names this commit (``mcp/settings.py:code_commit``); the images
#: have no .git for ``mcp/state.py`` to ask.
CODE_COMMIT_ENV = "KBOX_CODE_COMMIT"


def tree_commit(root=None) -> "str | None":
    """The commit ``root``'s tree holds: HEAD when ``rsi_core.deploy_guard.tracked_changes`` finds
    none (a release record's edit is no change), the installer marker's commit in a tree without
    .git, else None (a dirty tree has no commit to name)."""
    root = Path(root or repo_root())
    if not (root / ".git").exists():
        try:
            c = json.loads((root / INSTALLER_MARKER).read_text()).get("commit")
        except (OSError, ValueError, AttributeError):
            return None
        return c if isinstance(c, str) and _HEX40.fullmatch(c) else None
    try:     # the deploy guard's own rule: index-hidden edits count, release records do not
        from rsi_core import deploy_guard
        changes = deploy_guard.tracked_changes(root)
        head = _git(root, "rev-parse", "HEAD", check=False)
    except Exception:                       # noqa: BLE001 — git refused: no commit to name
        return None
    commit = head.stdout.strip()
    if changes or head.returncode or not _HEX40.fullmatch(commit):
        return None
    return commit


_COMMIT_ENV: dict = {}


def code_commit_env() -> dict:
    """``{KBOX_CODE_COMMIT: commit}``, or {} for a tree with no commit; read once per process so
    every image of one deploy or release names the same commit."""
    if "env" not in _COMMIT_ENV:
        commit = tree_commit()
        _COMMIT_ENV["env"] = {CODE_COMMIT_ENV: commit} if commit else {}
        if not commit:
            _say(f"{CODE_COMMIT_ENV} not baked: the tree has tracked changes or no commit")
    return dict(_COMMIT_ENV["env"])


def stamp_commit(image):
    """``image`` with the tree's commit as its last env layer: last, so a new commit rebuilds one
    ENV layer. Deploy side only (a container re-import runs no git and only defines images)."""
    import modal
    stamp = code_commit_env() if modal.is_local() else {}
    return image.env(stamp) if stamp else image


def _built(label, build):
    # Before any per-deploy env, so the release artifact (and its config Env compare) carries it.
    unstamped = build()
    img = stamp_commit(unstamped)
    _BUILT[label] = img
    _UNSTAMPED[label] = unstamped
    return publish_export(label, img)


#: Set only by a release run (scripts/publish_images.py): JSON naming the run, its Volume and the
#: files each image leaves out. Every image this process builds then ends with the export step,
#: which only reads the image and writes the published layers to the Volume.
PUBLISH_ENV = "CX_PUBLISH_EXPORT"
PUBLISH_MOUNT = "/cx-publish"
#: The indexes a release looks up the image's NVIDIA and PyTorch wheels on, in order of preference.
PUBLISH_INDEXES = ("https://pypi.nvidia.com", "https://download.pytorch.org/whl/cu132",
                   "https://pypi.org/simple")


def nvidia_sources() -> tuple:
    """(wheels, archives): every NVIDIA wheel pin and archive the image definitions fetch. A build
    may unpack and move them, so an export cannot find them from the image's own records."""
    from kernelbox import _gpu_cuda_gdb, modal_shared
    from kerneltools import cuda_toolchain
    wheels = list(cuda_toolchain.pin_requirements())
    wheels += [f"{p}=={cuda_toolchain.package_version(p)}"
               for p in (*modal_shared._GPU_EXTRA_PKGS, "nvidia-cuda-nvdisasm", "nvidia-cuda-cuobjdump")]
    archives = [{"url": _gpu_cuda_gdb.DEB_URL, "sha256": _gpu_cuda_gdb.DEB_SHA256, "kind": "deb"},
                {"url": modal_shared.CUDA_COMPAT_DEB_URL, "sha256": modal_shared.CUDA_COMPAT_DEB_SHA256,
                 "kind": "deb"},
                # only the members the image unpacks: the archive also bundles a Python whose
                # standard library equals the image's own
                {"url": modal_shared.NCU_ARCHIVE_URL, "sha256": modal_shared.NCU_ARCHIVE_SHA256, "kind": "tar",
                 "only": [f"nsight_compute-linux-x86_64-{modal_shared.NCU_VERSION}-archive/{k}"
                          for k in modal_shared.NCU_KEEP]}]
    pins = repo_root() / "studio/kernelscope/src/lineinfo_split/import_ptxas.json"
    if pins.is_file():
        archives += [{"url": p["archive"]["url"], "sha256": p["archive"]["sha256"], "kind": "tar",
                      "only": [p["member"]]}
                     for _v, p in sorted(json.loads(pins.read_text())["ptxas"].items())]
    return sorted(set(wheels)), archives


OS_SOURCES = """This image contains packages of its base Linux distribution, Debian or Ubuntu, in binary form.
Their copyright files are under /usr/share/doc, and /var/lib/dpkg/status names each package with its
exact version. The source of every one of those versions is available at no charge from the distribution:
  Debian: https://snapshot.debian.org/
  Ubuntu: https://launchpad.net/ubuntu/+source/<source package>
"""


def notices() -> dict:
    """{name: text} of the licence, the credits and each component's licence, for a published image."""
    root = repo_root()
    files = [root / "LICENSE", root / "THIRD_PARTY_NOTICES.md", *sorted((root / "licenses").glob("*.txt"))]
    return {str(p.relative_to(root)): p.read_text() for p in files} | {"OPERATING_SYSTEM_SOURCES.txt": OS_SOURCES}


def publish_export(label: str, image):
    """``image`` with the release's export step on top when PUBLISH_ENV is set, else ``image``."""
    import modal
    raw = (os.environ.get(PUBLISH_ENV) or "").strip()
    if not raw or not modal.is_local():
        return image
    spec = json.loads(raw)
    scripts = str(repo_root() / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import nvidia_parts
    wheels, archives = nvidia_sources()
    drop = [*spec.get("drop", {}).get("*", []), *spec.get("drop", {}).get(label, [])]
    _say(f"{label}: the release export runs on top of this image (run {spec['run']})")
    # The published config carries the image's own Entrypoint and Cmd (the GPU images' compat driver
    # choice), which the export step cannot see from inside.
    own_exec = image_exec(image)
    return image.run_function(
        nvidia_parts.export_image, volumes={PUBLISH_MOUNT: modal.Volume.from_name(spec["volume"], create_if_missing=True)},
        cpu=8, memory=32768, timeout=3600,
        kwargs={"run_id": spec["run"], "label": label, "wheels": wheels, "archives": archives,
                "indexes": list(PUBLISH_INDEXES), "drop": drop, "out_mount": PUBLISH_MOUNT,
                "exec_config": own_exec, "notices": notices()})


# The built images before their commit stamp, so attach_env can add both in one layer.
_UNSTAMPED: dict = {}


# Toolchain knobs: set at all, every image builds and nothing is recorded.
TOOLCHAIN_KNOBS = ("KBOX_CUDA_TOOLKIT_VERSION", "KBOX_CUDA_CCCL_VERSION", "KBOX_CUDA_WHEEL_INDEX")


def set_knobs(*names, environ=None) -> tuple:
    """Nonempty content-changing deploy variables block release-image reuse."""
    environ = os.environ if environ is None else environ
    return tuple(f"{n}={environ[n].strip()} (the release image ships its own)"
                 for n in names if (environ.get(n) or "").strip())


def _say(msg: str) -> None:
    print(f"[kbox_images] {msg}", file=sys.stderr, flush=True)


def image(label: str, build, *, blockers=()):
    """A checked digest pull, or ``build()``; a container re-import only builds definitions."""
    import modal
    if label not in LABELS + OPTIONAL_LABELS:
        raise PrebuiltError(f"{label!r} is not a deploy image ({', '.join(LABELS + OPTIONAL_LABELS)})")
    if not modal.is_local():
        return build()
    from kernelbox import modal_shared
    _BASES[label] = modal_shared.image_bases(BASE_OF.get(label, label))
    blocked = [b for b in (*blockers, *set_knobs(*TOOLCHAIN_KNOBS)) if b]
    KNOBS[label] = tuple(blocked)
    p = plan()
    if p["record"] is None:
        return _built(label, build)
    ent = p["record"]["images"].get(label)
    if ent is None:
        DECISIONS[label] = {"action": "build", "ref": None, "why": "the release did not publish it"}
        _say(f"{label}: building it (the release did not publish it)")
        return _built(label, build)
    blocked += list(bases_blockers(label, ent["bases"]))
    if blocked:
        why = "; ".join(blocked)
        DECISIONS[label] = {"action": "build", "ref": None, "why": why}
        _say(f"{label}: building it ({why})")
        return _built(label, build)
    DECISIONS[label] = {"action": "pull", "ref": ent["ref"],
                        "why": f"release {p['record']['commit'][:12]}"}
    _say(f"{label}: pulling {ent['ref']} (release {p['record']['commit'][:12]}, "
         + (f"secret {p['record']['secret']})" if p["record"]["secret"] else "public)"))
    return pull(ent["ref"], p["record"]["secret"], ent["restore"])


def pull(ref: str, secret, restore: bool):
    """A published image by digest, with NVIDIA's parts fetched into it when the release left them
    out. A Secret without the registry's keys fails the deploy here, by name."""
    import modal
    image = modal.Image.from_registry(ref, secret=modal.Secret.from_name(
        secret, required_keys=list(REGISTRY_KEYS)) if secret else None)
    return image.run_commands(RESTORE_COMMAND) if restore else image


def pulled() -> frozenset:
    """The labels this process pulled."""
    return frozenset(k for k, v in DECISIONS.items() if v["action"] == "pull")


# Deploy-shell variables the GPU image carries, as a thin ``.env`` layer even on a
# pull; reported, not blockers.
GPU_ENV_KNOBS = ("KBOX_TRUSTED_WORKER_RESERVE", "KBOX_GPU_WORKER_INPUT_ARENA_MIB",
                 "KBOX_GPU_WORKER_OUTPUT_ARENA_MIB",
                 "KBOX_GPU_WORKER_SIDE_INPUT_ARENA_MIB",
                 "KBOX_GPU_WORKER_SIDE_OUTPUT_ARENA_MIB",
                 "KBOX_VMM_ARENA_POOL_UNPLACED_MIB",
                 "KBOX_VMM_ARENA_POOL_SIDE_MIB",
                 "KBOX_BATCH_ARENA_HWM_CAP_MIB",
                 "KBOX_WORKER_CHECKOUT_WAIT_S",
                 # run_harness derives its child budget and result cap from these.
                 "KBOX_MODAL_GPU_TIMEOUT", "KBOX_HARNESS_RESULTS_MAX_BYTES",
                 "KBOX_INPUT_SHA256_MAX_MIB",
                 # an operator's worker-ready budget; unset keeps the default
                 "KBOX_WORKER_START_TIMEOUT_S",
                 # phased timing's dev lift: the evaluator checks idle_ms against it too; and the
                 # owner's cap on each phase, because the evaluator sizes the measured phase against
                 # the capped schema too
                 "KBOX_PHASED_DEV_CAPS", "KBOX_PHASED_MAX_PHASE_MS",
                 # TrustedGpu's own idle stop starts from the deploy's window; unset keeps 5 s
                 "KBOX_TRUSTED_GPU_IDLE_S",
                 # a container re-import must mark the snapshot phase as the deploy did
                 "KBOX_GPU_MEMORY_SNAPSHOT",
                 # an item's output total (8 GiB unset); the router refuses over it at submit, from
                 # the same deploy value (settings.MODAL_IMAGE_ENV)
                 "KBOX_ONE_OFF_MAX_OUTPUT_BYTES",
                 # the time split's off switch: a session asks for no kernel time (_kernel_time)
                 "KBOX_TIME_SPLIT")


_FUNCTION_ENV: dict = {}
_LAYER_ENV: dict = {}


def attach_env(label, image, env, *, always=False, functions=True):
    """Capture deploy env once: pulls use function secrets (no digest rebuild),
    frozen decorators an env layer."""
    pulled = DECISIONS.get(label, {}).get("action") == "pull"
    if pulled and functions:
        _FUNCTION_ENV[label] = dict(env)
        return image
    if not env and not always:
        return image
    if pulled:
        _LAYER_ENV[label] = dict(env)
    elif image is _BUILT.get(label):
        # One layer for the commit and the deploy env: each layer costs a build start and a save.
        import modal
        stamp = code_commit_env() if modal.is_local() else {}
        return _UNSTAMPED[label].env({**stamp, **env})
    return image.env(env)


def function_env(label) -> dict:
    return dict(_FUNCTION_ENV.get(label) or {})


# Every function Secret carries this, so none is empty: where its env lives.
DEPLOY_ENV_MARK = "KBOX_DEPLOY_ENV"


def function_secrets(label) -> list:
    """Exactly one first-position Secret in every mode: Modal hydrates by position, and a
    changed count crash-loops containers."""
    import modal
    env = function_env(label)
    where = "secret" if env else ("image" if modal.is_local() else "container")
    return [modal.Secret.from_dict({DEPLOY_ENV_MARK: where, **env})]


def deploy_entry():
    """The deploy log's ``prebuilt`` entry, or None without a record."""
    p = _PLAN.get(_switch())
    if not p or p["record"] is None:
        return None
    return {"record": p["rel"], "package": p["package"] or None, "commit": p["record"]["commit"],
            "images": {k: v["ref"] or f"built: {v['why']}" for k, v in sorted(DECISIONS.items())},
            "function_env": {k: dict(_FUNCTION_ENV[k]) for k, v in sorted(DECISIONS.items())
                             if v["action"] == "pull" and _FUNCTION_ENV.get(k)},
            "env_layers": {k: dict(_LAYER_ENV[k]) for k, v in sorted(DECISIONS.items())
                           if v["action"] == "pull" and _LAYER_ENV.get(k)}}


def preflight_skip(labels=None):
    """Skip local-file checks only when every image was pulled, revalidating first."""
    p = _PLAN.get(_switch())
    if not p or p["record"] is None:
        return None
    labels = tuple(DECISIONS) if labels is None else labels
    revalidate()
    if any(DECISIONS.get(label, {}).get("action") != "pull" for label in labels):
        return None
    rec = p["record"]
    return (f"every image ({', '.join(labels)}) is the release's, pulled by digest "
            f"(release {rec['commit'][:12]}, record {p['rel']}, this tree the release's, "
            f"its pins this tree's); the release checked the files those images ship")


def revalidate() -> None:
    """Before deploying pulls, recheck package, record bytes, tree, pins and bases."""
    p = _PLAN.get(_switch())
    if not p or p["record"] is None or not pulled():
        return
    root, rel = p["root"], p["rel"]
    try:
        now = record_rel()
    except ValueError as exc:
        now = f"none ({exc})"
    if now != rel:
        raise PrebuiltError(f"KBOX_PACKAGE changed since the images were chosen (they are "
                            f"{rel}'s, the environment now names {now}); deploy again")
    try:
        record, raw = _record_state(root, rel)
    except PrebuiltError as exc:
        raise PrebuiltError(f"the release record changed since the images were chosen "
                            f"({exc}); deploy again") from None
    if record is None:
        raise PrebuiltError(f"the release record {rel} disappeared since the images "
                            "were chosen; deploy again")
    if raw != p["raw"]:
        raise PrebuiltError(f"the release record {rel} changed since the images "
                            "were chosen; deploy again")
    probs = (tree_problems(root, record, rel) + pin_problems(root, record)
             + bases_problems(record, p["package"]))
    if probs:
        raise PrebuiltError("the tree changed since the images were chosen; deploy again:\n  "
                            + "\n  ".join(probs))


# Build products the release comparison exempts: bytecode, compiled tools, scheduler caches and
# the identity bake.

_BUILD_PRODUCT = re.compile(r"(?:.*/__pycache__/[^/]+\.pyc|/opt/kbox-src/(?:kernelbox|kerneltools)/build/.*"
                            r"|/opt/kbox-src/identity\.baked\.json"
                            r"|/opt/stall_data/BUNDLE\.VERIFIED\.json"
                            r"|/opt/stall_data/_fastload/(?:\.last_sweep|\.sweep\.lock|_swept"
                            r"|[0-9a-f]{64}\.json"          # a tables tier's code map
                            r"|(?:rw_synth|tables-sm_[0-9]+[a-z]?)-[0-9a-f]{24}(?:-[0-9a-f]{64})?"
                            r"\.pkl))")


def source_roots(files) -> tuple:
    """Each uploaded top-level /opt root; uploads elsewhere refuse."""
    roots = set()
    for remote in files:
        parts = remote.split("/")
        if len(parts) < 3 or parts[0] or parts[1] != "opt":
            raise PrebuiltError(f"{remote}: an image upload outside /opt; "
                                "name its root here before comparing")
        roots.add("/".join(parts[:3]))
    return tuple(sorted(roots))


def manifest_digest(files: dict) -> str:
    blob = json.dumps(dict(sorted(files.items())), separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


EXPORT_ROOTS = ("/opt", "/usr/local")


def tree_listing(roots) -> dict:
    """File modes and digests, link targets and directory modes, links not followed."""
    out = {}

    def add(path):
        if os.path.islink(path):
            out[path] = "link:" + os.readlink(path)
        elif os.path.isfile(path):
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[path] = f"file:{os.stat(path).st_mode & 0o7777:o}:{h.hexdigest()}"

    for root in roots:
        if not os.path.isdir(root) or os.path.islink(root):
            add(root)
            continue
        for d, dirs, names in os.walk(root):
            out[d] = f"dir:{os.stat(d).st_mode & 0o7777:o}"
            for n in dirs:
                if os.path.islink(os.path.join(d, n)):
                    add(os.path.join(d, n))
            for n in names:
                add(os.path.join(d, n))
    return out


def manifest_problems(want: dict, got: dict) -> list:
    """Every upload digest present and no unexpected source file (build products excepted)."""
    probs = []
    for path, sha in sorted(want.items()):
        have = got.get(path)
        if have is None:
            probs.append(f"missing: {path}")
        elif not (have.startswith("file:") and have.rpartition(":")[2] == sha):
            probs.append(f"changed: {path} ({have[:24]}, the build {sha[:12]})")
    roots = source_roots(want)
    for path, have in sorted(got.items()):
        if path in want or not any(path == r or path.startswith(r + "/") for r in roots):
            continue
        if have.startswith("dir:"):
            continue
        if have.startswith("link:"):
            target = os.path.normpath(os.path.join(os.path.dirname(path), have[5:]))
            if target in want:
                continue
        elif _BUILD_PRODUCT.fullmatch(path):
            continue
        probs.append(f"unexpected: {path} ({have[:20]})")
    return probs


def listing_problems(built: dict, pulled_listing: dict) -> list:
    """Exact built/pulled inventory equality."""
    probs = []
    for path in sorted(set(built) | set(pulled_listing)):
        a, b = built.get(path), pulled_listing.get(path)
        if a == b:
            continue
        probs.append(f"missing: {path}" if b is None else f"unexpected: {path} ({b[:24]})"
                     if a is None else f"changed: {path} ({b[:24]}, the build {a[:24]})")
    return probs


def container_packages() -> dict:
    """Interpreter distribution versions and available dpkg-query package versions."""
    from importlib import metadata
    out = {(d.metadata["Name"] or "?").lower(): d.version for d in metadata.distributions()}
    try:
        deb = subprocess.run(["dpkg-query", "-W", "-f", "${Package}\t${Version}\n"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return out
    for line in deb.stdout.splitlines() if deb.returncode == 0 else ():
        name, _, version = line.partition("\t")
        out["deb:" + name] = version
    return out


def package_problems(built: dict, pulled_packages: dict) -> list:
    return listing_problems(built, pulled_packages)


# Variables any two containers differ in: ids, credentials, host. Widen only on evidence.
_RUNTIME_ENV = re.compile(r"HOSTNAME|MODAL_[A-Z0-9_]*_ID|MODAL_[A-Z0-9_]*TOKEN[A-Z0-9_]*"
                          r"|MODAL_REGION|MODAL_CLOUD_PROVIDER")


def oci_config_env(config) -> dict:
    """Parse image config.Env, refusing entries without NAME=value."""
    env = {}
    for item in ((config or {}).get("config") or {}).get("Env") or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise PrebuiltError(f"config Env entry {item!r} is not NAME=value")
        env[name] = value
    return env


def expected_config_env(image, base_env: dict) -> dict:
    """Apply image ENV commands to the base config in layer order;
    unquoted substitution refuses."""
    import shlex
    from kernelbox import modal_manifest
    env = dict(base_env)
    for layer in modal_manifest.image_layers(image):
        for cmd in layer["commands"]:
            if not cmd.startswith("ENV "):
                continue
            rest = cmd[4:].strip()
            lexer = shlex.shlex(rest, posix=True)
            lexer.whitespace_split = True
            lexer.commenters = ""
            words = list(lexer)
            unquoted = re.sub(r"'[^']*'", "", rest)
            if "$" in unquoted:
                raise PrebuiltError(f"{cmd!r} refers to a variable: evaluate it before "
                                    "comparing config environments")
            if words and "=" not in words[0]:  # legacy ENV NAME value
                env[words[0]] = " ".join(words[1:])
                continue
            for word in words:
                name, sep, value = word.partition("=")
                if not sep:
                    raise PrebuiltError(f"cannot read {cmd!r}")
                env[name] = value
    return env


def image_exec(image) -> dict:
    """The ENTRYPOINT and CMD the image's own layers set, as an OCI config's Entrypoint and Cmd:
    {} when they set neither, so a published config keeps the base's. Each Modal layer is one
    Dockerfile built FROM the layer before, so a layer's ENTRYPOINT clears a CMD inherited from an
    earlier layer and keeps one its own Dockerfile sets, as Docker does. Directives match in any
    case, as in a Dockerfile. Exec (JSON list) form only, because a shell form needs the shell it
    runs under. A layer that sets WORKDIR, USER, SHELL or STOPSIGNAL is refused, because the
    published config carries the base's values for those."""
    from kernelbox import modal_manifest
    out = {}
    for layer in modal_manifest.image_layers(image):
        own = {}
        for cmd in layer["commands"]:
            word, _, rest = cmd.strip().partition(" ")
            word = word.upper()
            if word in ("WORKDIR", "USER", "SHELL", "STOPSIGNAL"):
                raise PrebuiltError(f"{cmd!r}: a published image keeps the base's {word}, so a "
                                    "KernelBox image must not set one")
            if word not in ("ENTRYPOINT", "CMD"):
                continue
            try:
                argv = json.loads(rest)
            except ValueError:
                argv = None
            if not (isinstance(argv, list) and all(isinstance(a, str) for a in argv)):
                raise PrebuiltError(f"{cmd!r} is not in exec form (a JSON list of strings)")
            own["Entrypoint" if word == "ENTRYPOINT" else "Cmd"] = argv or None
        if "Entrypoint" in own:
            out = {"Entrypoint": own["Entrypoint"], "Cmd": own.get("Cmd")}
        elif "Cmd" in own:
            out["Cmd"] = own["Cmd"]
    return out


def exec_config(base_config: dict, own: dict) -> dict:
    """The Entrypoint and Cmd a published config must carry: the base config's, with the image's
    own (``image_exec``) over them. An empty list counts as unset on both sides, as in an OCI
    config and in ``publish_images.published_config``."""
    cfg = {k: (base_config or {}).get(k) or None for k in ("Entrypoint", "Cmd")}
    cfg.update({k: v or None for k, v in own.items()})
    return cfg


def config_env_problems(expected: dict, got: dict) -> list:
    """Exact published config env equality."""
    return listing_problems(expected, got)


def container_env() -> dict:
    return dict(os.environ)


def env_problems(built: dict, pulled_env: dict) -> list:
    """Container environments equal except runtime ids, tokens and placement."""
    probs = []
    for k in sorted(set(built) | set(pulled_env)):
        if _RUNTIME_ENV.fullmatch(k):
            continue
        if k not in pulled_env:
            probs.append(f"missing: {k}={built[k]!r}")
        elif k not in built:
            probs.append(f"unexpected: {k}={pulled_env[k]!r}")
        elif built[k] != pulled_env[k]:
            probs.append(f"changed: {k}={pulled_env[k]!r}, the build {built[k]!r}")
    return probs


# os-release ID and VERSION_ID, Python major.minor and glibc per base ref.
BASE_FACTS = {
    "python:3.12.14-slim-trixie": {"os_id": "debian", "os_version": "13", "python": "3.12"},
    "nvidia/cuda:13.5.0-devel-ubuntu24.04": {"os_id": "ubuntu", "os_version": "24.04",
                                             "python": "3.12"},
}

_NVDISASM_VERSION = re.compile(r"V([0-9]+\.[0-9]+\.[0-9]+)")


def container_host() -> dict:
    osr = {}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                osr[k] = v.strip().strip('"')
    except OSError:
        pass
    libc = os.confstr("CS_GNU_LIBC_VERSION") if hasattr(os, "confstr") else ""
    return {"os_id": osr.get("ID"), "os_version": osr.get("VERSION_ID"),
            "python": f"{sys.version_info[0]}.{sys.version_info[1]}",
            "glibc": libc.split()[-1] if libc else None}


def container_toolkit() -> dict:
    """The container's ``{"nvdisasm", "nvrtc"}`` versions, None when absent. The nvdisasm is the
    one the image's own code runs, as rsi_core.nvdisasm (the one door) finds and identifies it
    there: $NVDISASM (the nvdisasm-only images set it), then PATH, $CUDA_HOME/bin and
    /usr/local/cuda/bin."""
    from rsi_core import nvdisasm as nvd
    try:
        m = _NVDISASM_VERSION.search(nvd.identity().banner)
    except nvd.Unavailable:
        m = None
    nv = m.group(1) if m else None
    try:
        from importlib import metadata
        nvrtc = metadata.version("nvidia-cuda-nvrtc")
    except Exception:  # noqa: BLE001 - absent, or unreadable: reported as None
        nvrtc = None
    return {"nvdisasm": nv, "nvrtc": nvrtc}


def base_problems(bases: dict, built: dict, pulled: dict, from_ref: str) -> list:
    """The build's ``FROM`` must be the recorded base and each container host what it gives."""
    ref = [] if from_ref == bases["base"] else [
        f"the build's FROM is {from_ref!r}, the record's base is {bases['base']!r}"]
    facts = BASE_FACTS.get(bases["base"])
    if facts is None:
        return ref + [f"no known OS/Python/glibc for the base {bases['base']!r} (BASE_FACTS)"]
    from kernelbox import modal_bins
    glibc = modal_bins.IMAGE_BASES.get(bases["base"])
    want = dict(facts, glibc=".".join(map(str, glibc)) if glibc else None)
    probs = list(ref)
    for side, host in (("built", built), ("pulled", pulled)):
        host = host or {}
        for k, v in want.items():
            if host.get(k) != v:
                probs.append(f"{side} {k} is {host.get(k)!r}, the base {bases['base']} gives {v!r}")
    return probs


def toolkit_problems(want: str, built: dict, pulled: dict, need_nvrtc: bool = True,
                     oracle: str | None = None) -> list:
    """NVRTC not at CUDA ``want`` (skipped for the MCP image), and nvdisasm not at the oracle's
    build ``oracle`` (default ``rsi_core.toolkit.ORACLE_VERSION``), which moves with the evidence,
    not with the compilers."""
    from rsi_core import toolkit
    oracle = oracle or toolkit.ORACLE_VERSION
    probs = []
    w = _numeric(want)
    for side, tk in (("built", built), ("pulled", pulled)):
        tk = tk or {}
        if not tk.get("nvdisasm"):
            probs.append(f"{side}: nvdisasm reported no version")
        elif _numeric(tk["nvdisasm"]) != _numeric(oracle):
            probs.append(f"{side}: nvdisasm is {tk['nvdisasm']}, the tree pins the oracle at {oracle}")
        if need_nvrtc and not tk.get("nvrtc"):
            probs.append(f"{side}: no nvidia-cuda-nvrtc wheel found (the tree pins {want})")
        elif tk.get("nvrtc") and _numeric(tk["nvrtc"]) != w:
            probs.append(f"{side}: the nvidia-cuda-nvrtc wheel is {tk['nvrtc']}, the tree pins {want}")
    return probs
