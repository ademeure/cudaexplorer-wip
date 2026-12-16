"""Find the data roots a viewer launch should point at (`--corpus auto`).

serve.py serves whatever architectures its data roots cover; the corpus search indexes and the
scheduler bundle live outside the checkout and used to be re-derived by hand (a viewer once served
four arches of ten). CORPUS_INDEXES and SASS_SCHED_DATA take the root covering the most arches;
CORPUS_INDEX_BIN takes the first root, in order, with an executable helper.

Returns NAME -> VALUE for knobs it resolved, never one already set in the environment (set-to-empty
included; what empty means is the consumer's business). It never emits SASS_SCHED_ARCHES, a strict
filter whose unknown tokens disable the scheduler. Replaced discover_data.py (VIEWER plan P2).

Roots: $VIEWER_DATA_ROOTS (os.pathsep list, replacing the defaults) else DEFAULT_ROOTS, which name
no user's checkout (root rule 2); under each it looks for corpus index members
(`<root>/sm_*/meta.json` or `<root>/meta.json`), a scheduler bundle (`<root>` or `<root>/scheduler`)
and the packed helper (`<root>/bin/corpus-index`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Mapping, TextIO

# Order breaks coverage ties, and the first root with a helper names CORPUS_INDEX_BIN.
DEFAULT_ROOTS = (
    "~/viewer_data",
    "~/stall_data",
    "/var/tmp",
)

_TOOLS = Path(__file__).resolve().parents[2] / "tools"


def roots(env: Mapping[str, str]) -> list[Path]:
    """$VIEWER_DATA_ROOTS replaces the defaults: an operator who names roots has said where to look."""
    configured = env.get("VIEWER_DATA_ROOTS")
    # Set-but-empty means no roots.
    raw = configured.split(os.pathsep) if configured is not None \
        else list(DEFAULT_ROOTS)
    seen, out = set(), []
    for item in raw:
        path = Path(item).expanduser()
        if item and path.is_dir() and path not in seen:
            seen.add(path)
            out.append(path)
    return out


def is_index_member(path: Path) -> bool:
    """A `meta.json` alone is a marker; requiring the kernel list keeps abandoned markers from out-
    scoring a real index."""
    return (path / "meta.json").is_file() and (
        (path / "kernels.jsonl").is_file() or (path / "index.tsv").is_file())


def corpus_members(root: Path) -> list[Path]:
    """Per-arch packed index members under `root`, deterministically ordered."""
    members = sorted(d for d in root.glob("sm_*") if is_index_member(d))
    if not members and is_index_member(root):
        return [root]
    return members


def scheduler_arches(bundle: Path, log: TextIO = sys.stderr) -> tuple[str, ...]:
    """Arches the bundle carries, from the scheduler's own manifest, validated as serve.py's
    _load_scheduler does: an unusable bundle fails at launch and disables the scheduler, so it
    covers nothing."""
    # v10 = the 2026-08-18 generation; v8 for pre-flip bundles.
    tables = [n for n in ("tables_v10.json", "tables_v8.json") if (bundle / n).is_file()]
    if not tables:
        return ()
    if str(_TOOLS) not in sys.path:
        sys.path.insert(0, str(_TOOLS))
    try:
        from stall.sass_sched import ArtifactBundle  # noqa: PLC0415

        loaded = ArtifactBundle(data_dir=os.fspath(bundle))
        loaded.validate(want_yield=True, want_verify=True)
        return tuple(loaded.supported_arches())
    except Exception as exc:  # noqa: BLE001 - discovery must never break a launch
        # Present but unusable is not "not a bundle": say so, or a broken deployment reads as an
        # empty box.
        print(f"corpus auto: scheduler bundle candidate {bundle} has "
              f"{tables[0]} but is unusable ({exc}); not counting it",
              file=log)
        return ()


def discover(env: Mapping[str, str], log: TextIO = sys.stderr) -> dict[str, str]:
    best_corpus: list[Path] = []
    best_bundle: tuple[tuple[str, ...], Path | None] = ((), None)
    helper: Path | None = None
    searched = roots(env)
    for root in searched:
        members = corpus_members(root)
        if len(members) > len(best_corpus):
            best_corpus = members
        for candidate in (root, root / "scheduler"):
            arches = scheduler_arches(candidate, log)
            if len(arches) > len(best_bundle[0]):
                best_bundle = (arches, candidate)
        candidate = root / "bin" / "corpus-index"
        # Executable, not merely present, or serve.py would not fall back to a working helper on
        # PATH.
        if helper is None and os.access(candidate, os.X_OK) \
                and candidate.is_file():
            helper = candidate

    found: dict[str, str] = {}
    if best_corpus:
        found["CORPUS_INDEXES"] = os.pathsep.join(map(os.fspath, best_corpus))
    arches, bundle = best_bundle
    if bundle is not None:
        found["SASS_SCHED_DATA"] = os.fspath(bundle)
    if helper is not None:
        found["CORPUS_INDEX_BIN"] = os.fspath(helper)

    # Warn about absent scheduler data unless the knob was set explicitly.
    if "SASS_SCHED_DATA" not in env:
        if bundle is not None:
            print(f"corpus auto: scheduler bundle covers {len(arches)}"
                  f" arch(es) at {bundle}: {', '.join(arches)}",
                  file=log)
        elif env.get("VIEWER_DATA_ROOTS") is None:
            print("corpus auto: no usable scheduler bundle under "
                  + (os.pathsep.join(map(os.fspath, searched)) or "(no roots)")
                  + " — the viewer will serve WITHOUT the scheduler (VIEWER_DATA_ROOTS names "
                  "the roots to search)", file=log)
    out = {k: v for k, v in found.items() if k not in env}

    # Named roots warn when unresolved knobs would fall back outside them.
    if env.get("VIEWER_DATA_ROOTS") is not None:
        unresolved = [k for k in ("CORPUS_INDEXES", "SASS_SCHED_DATA")
                      if k not in out and k not in env]
        if unresolved:
            print(f"corpus auto: VIEWER_DATA_ROOTS names no usable "
                  f"{', '.join(unresolved)}; serve.py will fall back to its "
                  f"own defaults, which are OUTSIDE those roots",
                  file=log)
    return out

