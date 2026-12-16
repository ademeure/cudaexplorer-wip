"""The release's guest scheduler folder, ``<release>/guest_sched``: the scheduler's fast-load entries for every arch a
guest may build inline SASS for, so that an arch lane of the guest serve loads its arch's scheduler warm. A warm load
took 5.0 to 6.4 s and 705 to 868 MiB of RSS, while a cold one in the jail, which may write no cache, took 41 to 165 s
(measured on the host, 2026-12-07; docs/VISITOR_PREVIEW.md "Inline SASS for another arch").

The release's fast-load bake builds the folder outside any jail before the release serves, then makes it read-only,
with its files at 0444 and the folder at 0555 (studio/cloud/selfhost/_kg_service.py:bake_guest_sched). The release's
environment names it in ENV (_kg_common.child_env). The guest serve then reads it in place of the scheduler bundle's
own _fastload (guests.GuestServe): it sets FASTLOAD_DIR_ENV, which moves every fast-load lookup of its processes to the
folder, and its jail grants the folder, read-only, and leaves out the bundle's _fastload, which other processes write
and which holds the row reader's answers. Nothing of a person's is in the folder, because every entry is derived from
the release's bundle, schemas and code.

Stdlib only at import, because the self-host's release code imports it (docs/PUBLIC_API.md).
"""
import os

#: the arches a guest may name, those the SASS tools serve well: a plain build costs a worker about
#: 5 MiB more for each arch it built for, and the serve 3 MiB (measured on the host), so nothing caps them. The
#: page lists the same ones (webui/browserkernel.js GUEST_ARCHES)
GUEST_ARCHES = ("sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_107a", "sm_120a")
#: the folder's name in a release, beside its scheduler bundle (sched) and its header precompile set (pch)
FOLDER = "guest_sched"
#: the release environment's name for the folder, set only where the release has one
ENV = "KSCOPE_GUEST_SCHED"
#: sass-isa's switch that moves a process's fast-load folder (sass-isa/tools/stall/artifact_io.py:fastload_dir)
FASTLOAD_DIR_ENV = "SASS_SCHED_FASTLOAD_DIR"


def bake_archs(own: str) -> list:
    """The arches the release's bake builds the folder for: every guest arch, and the box's own ``own`` where it is not
    one of them, because a guest serve forked from the cold template loads the box's arch from the folder too."""
    return [*GUEST_ARCHES, *([own] if own and own not in GUEST_ARCHES else [])]


def folder():
    """The folder ENV names, by its real path, or None when ENV names none, the name is not absolute, the folder is
    missing, anyone may still write it (the bake makes it read-only last, once its check found every entry there), or
    it may be no read root (tool_roots.safe_root: neither overbroad nor a secret). The guest serve then reads the
    bundle's own _fastload, as it did before the folder existed."""
    raw = os.environ.get(ENV, "").strip()
    if not os.path.isabs(raw):
        return None
    real = os.path.realpath(raw)
    try:
        if not os.path.isdir(real) or os.stat(real).st_mode & 0o222:
            return None
    except OSError:
        return None
    from .tool_roots import safe_root
    return real if safe_root(real) else None
