"""Artifact names: the sanitizer every client-supplied name passes, and the artifact a project
target builds into. Engines that run without the serve (retention) need both, so they live here
and serve/validate.py and serve/project2_store.py import them from this module. Also the size
rule every posted file path and pack member name passes (:func:`path_size_error`).
"""
from __future__ import annotations

import hashlib
import os
import re

_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_NAME = 128                     # well below NAME_MAX=255

#: a kernel's reference twin, the reference its source states, is ``<kernel>__ref`` (serve/ref_blocks_build.py
#: builds it on demand, and its
#: ``twin_of`` also checks that the kernel is stored and the twin is no import)
TWIN_SUFFIX = "__ref"

#: the sticky marks in a kernel's work dir that say who made or touched it (serve/kernel_marks.py:
#: made over /mcp, and touched by a person); a pack never carries them (items/pack.py)
KERNEL_MARK_FILES = ("made_via_mcp.json", "person_touched.json")


def twin_name(name: str) -> str:
    """The twin artifact of kernel ``name``."""
    return name + TWIN_SUFFIX


def is_twin(name) -> bool:
    """Whether artifact ``name`` (with or without ``.json``) is named as a kernel's reference twin."""
    if not isinstance(name, str):
        return False
    stem = name[:-5] if name.endswith(".json") else name
    return stem.endswith(TWIN_SUFFIX) and len(stem) > len(TWIN_SUFFIX)


def kernel_of(name: str) -> str:
    """The kernel a twin belongs to (without ``.json``, which ``is_twin`` reads past); any other
    name is its own kernel."""
    if not is_twin(name):
        return name
    stem = name[:-5] if name.endswith(".json") else name
    return stem[:-len(TWIN_SUFFIX)]

#: Names the data dir D and the work dir W keep for themselves at their top level, so no kernel may
#: take one: a kernel's artifact is ``D/<name>.json`` and its work dir is ``W/<name>/``. Each entry names its owner. Names compare in
#: lower case, so that a case-insensitive file system cannot alias a kernel onto one of these.
#: serve/kernel_delete.py refuses the same set, so a kernel that can be made can also be deleted.
#: Dotted entries (``.stages``, ``.views`` and the like) need no entry, because no kernel name
#: holds a dot (``_sanitize_name``), but ``failed_runs.d`` is listed so that kernel_delete's scan of
#: W does not take that directory for a kernel.
RESERVED_NAMES = frozenset({
    # the item store (items/__init__.py, items/heads.py) and its layout stamp
    "items", "heads", "format",
    # derived views (items/views.py:VIEWS) and the kernel metadata view
    "index", "rindex", "vindex", "xindex", "tindex", "sindex", "mindex", "kernel_meta",
    # the serve's own files at the top of D
    "settings",                  # serve settings
    "tutorials_offered",         # tutorial.py, kernel_delete.py:OFFERED_FILE
    "actor_refs",                # items/actor_refs.py:REFS_FILE
    "power_artifacts",           # power_ledger.py:LEDGER_NAME
    "import_events",             # serve/import_records.py:EVENTS_FILE
    "compileiq_campaigns",       # serve/compileiq_ops.py:LEDGER_FILE
    "build_memo",                # serve/buildmemo.py:MEMO_FILE
    "course_installed",          # preset_bake.py:COURSE_RECORD
    "shipped_sources",           # tutorial_bundle.py:SHIPPED_FILE
    "retention",                 # retention.py:SETTING
    "notes", "authored", "deployment",   # kept by serve/kernel_delete.py since it was written
    # the page's browser-only kernel and the name its editor builds as (webui/browserkernel.js, liveedit.js's _live):
    # no kernel takes either, so every request that names one is the page's
    "in_browser", "in_browser_live",
    # directories at the top of D
    "projects",                  # serve/project2_store.py
    "drafts",                    # serve/drafts.py:DRAFTS_DIR
    "tutorials_prior",           # tutorial.py:PRIOR_DIR
    "store", "versions",         # the old store and version files (store/, versions.py)
    "ktime",                     # serve/ktime_ops.py
    "sasstrace",                 # serve/sasstrace_ops.py
    "ncu_reports",               # serve/profile_reports.py:_REPORT_DIRNAME
    "reports",                   # serve/numscope_ops.py:_REPORTS_SUBDIR
    "smside",                    # serve/smside_ops.py:_SUBDIR
    "h5",                        # run payloads (items/run_payloads.py:H5)
    "failed_runs", "failed_runs.d",      # failed-run records (runs)
    # directories at the top of W
    "build_memo_deps",           # serve/buildmemo.py:DEPS_DIR
    "captures",                  # serve/capture_ops.py
    "plan_headers",              # serve/plan_header.py:HEADERS_DIRNAME
})
RESERVED_NAME_CODE = "reserved_name"
RESERVED_NAME_HINT = "choose another kernel name"

#: The scratch files a build of a single-file kernel writes in the kernel's own work directory, beside its
#: ``<kernel>.cu`` and its served ``<kernel>.cubin`` and ``<kernel>.ptx`` (verify.py, verify_modid.py and pipeline.py
#: write them in the build directory, which for such a kernel is that work directory). A kernel named after one would
#: have its cubin replaced or removed by every build, so no new kernel takes one of these names. A kernel that
#: has one already keeps it, and every reader of existing data is unchanged; a pack import brings such a kernel in as
#: it was, as existing data.
#: tests/test_reserved_kernel_names.py checks this list against the names those modules write.
BUILD_SCRATCH_NAMES = frozenset({"orig", "split", "unsplit", "selfwitness", "modidwit"})


def scratch_name_error(name) -> "str | None":
    """Why a NEW kernel cannot take ``name`` because a build writes a scratch file of that name in the kernel's
    folder (:data:`BUILD_SCRATCH_NAMES`), or None. Only the ops that make a kernel ask it, and only for a name no
    kernel holds yet (launch.records.new_kernel_scratch_error)."""
    if isinstance(name, str) and name.lower() in BUILD_SCRATCH_NAMES:
        return (f"name {name!r} is reserved because a build writes a scratch file named {name.lower()}.cubin in the "
                "kernel's folder, which would replace or delete this kernel's cubin")
    return None



def is_reserved_name(name) -> bool:
    """Whether ``name``, compared in lower case, is one the data dir or work dir keeps. The part
    before a first dot counts too, because a name such as ``settings.fast`` (which only a caller
    that skips ``_sanitize_name`` can pass, the batch pipeline among them) would make
    ``D/settings.fast.json``, a file of the reserved name's family."""
    if not isinstance(name, str):
        return False
    low = name.lower()
    return low in RESERVED_NAMES or low.split(".", 1)[0] in RESERVED_NAMES


def reserved_name_error(name) -> "str | None":
    """Why ``name`` cannot name a kernel because the data dir or work dir keeps it, or None. Every
    op that makes a kernel refuses it with ``RESERVED_NAME_CODE`` before it writes a byte, and so
    does every writer of a picker row (catalog_heads.picker_head), which every new kernel reaches."""
    if is_reserved_name(name):
        return (f"name {name!r} is reserved: the data dir keeps its own {name.lower()}.json or "
                f"{name.lower()}/ there")
    return None


def _sanitize_name(name: str) -> str:
    """Collapse anything path-like out of a client-supplied artifact name."""
    clean = _NAME_RE.sub("_", (name or "").strip()).strip("_.")
    return clean or "live"


def kernel_name_of_source(src_path: str) -> str:
    """The kernel a build of ``src_path`` makes, and the name of its build directory: the file stem
    through ``_sanitize_name``, the sanitizer every serve op reads a name through, so the kernel
    is one every op (kernel_delete among them) can reach. ``my.kernel.cu`` makes ``my_kernel``."""
    return _sanitize_name(os.path.splitext(os.path.basename(src_path))[0])


# A posted file path's size: deep and long enough for a real source tree, and small enough that a
# check which builds every directory above a path, as the include guard does, stays cheap. A part is
# at most NAME_MAX.
MAX_PATH_PARTS = 64
MAX_PART_BYTES = 255
MAX_PATH_BYTES = 1024


def path_size_error(rel: str, *, max_bytes: int = MAX_PATH_BYTES,
                    max_parts: int = MAX_PATH_PARTS) -> "str | None":
    """Why the ``/``-separated path ``rel`` is too long or too deep, or None. The path is not
    quoted back, since it may be megabytes long. A pack member passes wider caps (items/pack.py)."""
    size = len(rel.encode("utf-8", "surrogatepass"))
    if size > max_bytes:
        return f"is {size} bytes; the most is {max_bytes}"
    parts = rel.split("/")
    if len(parts) > max_parts:
        return f"has {len(parts)} parts; the most is {max_parts}"
    longest = max(len(p.encode("utf-8", "surrogatepass")) for p in parts)
    if longest > MAX_PART_BYTES:
        return f"has a part of {longest} bytes; the most is {MAX_PART_BYTES}"
    return None


#: What no path nvcc is started on may hold (nvtools_compile.shell_live_path), so what no pack member's name may hold
#: either (items/pack.py). nvcc puts each path in double quotes in the shell lines it runs its steps by (cicc,
#: ptxas, the host compiler): $ and a backquote expand there, and a double quote ends the quoting. A backslash
#: only escapes the next character and a line end stays inside the quotes, so a name with one may compile today,
#: but how nvcc quotes is not documented, and no plain name holds either. A blank is inert there.
SHELL_LIVE = ('$', '`', '"', '\\', '\n', '\r')


#: the folders of a kernel's work directory that hold the kernel's own files, its source tree and
#: its launch plans, which a tree build's target folder is never
KERNEL_FILE_DIRS = frozenset({"tree", "plans"})


def target_dir_name(kernel: str) -> str:
    """The folder in its kernel's work directory that a tree build making ``kernel`` writes in: a
    main called tree.cu or plans.cu writes in ``tree.build`` or ``plans.build``, never in the
    kernel's own files."""
    return kernel + ".build" if kernel in KERNEL_FILE_DIRS else kernel


def artifact_name(pid: str, tid: str) -> str:
    """A readable prefix plus a hash of the exact pair: sanitizing and truncation alone could collide."""
    h = hashlib.sha256(f"{pid}\0{tid}".encode()).hexdigest()[:8]
    return f"{_sanitize_name(f'{pid}__{tid}')[:100]}_{h}"
