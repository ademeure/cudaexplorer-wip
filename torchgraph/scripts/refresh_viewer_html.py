#!/usr/bin/env python3
"""Give saved TorchGraph viewer pages the current viewer, without a new capture.

    python scripts/refresh_viewer_html.py OUT_DIR PAGE.html [PAGE.html ...]

A viewer page is torch_graph/viewer_template.html with a dozen values filled in (the graph data, the
title, the embedded H5). This reads those values back out of each saved page and fills them into the
template as it is now, so an old capture gains whatever the viewer has learnt since. Each result goes
to OUT_DIR under the page's own name; a saved page is never written to. It needs no torch, but it
writes through rsi_core.io, so it needs core/ (rsi-core) importable, as in this repository's environment.
"""
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

from rsi_core.io import atomic_path

_PKG_DIR = Path(__file__).resolve().parent.parent / "torch_graph"
TEMPLATE = _PKG_DIR / "viewer_template.html"


def _load_render_viewer_template():
    path = _PKG_DIR / "viewer_render.py"
    spec = importlib.util.spec_from_file_location("viewer_render", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {_PKG_DIR / 'viewer_render.py'}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.render_viewer_template


render_viewer_template = _load_render_viewer_template()

# Each template field, in page order, with the text that stands right before and right after it in a
# saved page. The search for a field starts where the previous one ended. The inlined h5web script
# bundle is third-party text that may hold anything, so its end is the LAST place the text after it
# occurs: what follows it is the template's module script and one-line JSON, which never hold that
# text. The CSS bundle comes before the whole page body, so its end must occur exactly once instead
# (read_fields checks). The JSON values are written on one line (visualizer.py's json.dumps has no
# indent), so an "after" that holds a newline cannot occur inside one.
FIELDS = [
    ("title", "<title>", "</title>\n", "first"),
    ("h5web_bundle_css", "</style>\n", '\n</head>\n<body>\n<div id="outer">\n', "first"),
    ("target_kernels_panel", '<div id="layer-chips"></div>\n', '    <div id="stats"></div>\n', "first"),
    ("fw_data_json", "\nconst FW_DATA = ", ";\nconst BW_DATA = ", "first"),
    ("bw_data_json", "", ";\nconst OPT_DATA = ", "first"),
    ("opt_data_json", "", ";\nconst PRIMARY_GRAPH = '", "first"),
    ("primary_graph", "", "';\n", "first"),
    ("target_kernels_json", "\nconst TARGET_KERNELS = ", ";\nfunction getGraphData(", "first"),
    ("h5web_bundle_js", "</script>\n\n", '\n<script type="module">\nconst H5WEB_ENABLED = ', "last"),
    ("h5web_enabled", "", ";\nconst EMBEDDED_H5 = ", "first"),
    ("embedded_h5_json", "", ";\nwindow.H5_NODE_MAPS = ", "first"),
    ("h5_node_maps_json", "", ";\n", "first"),
]
# The text around the fields that the template writes once. Outside the two bundles, which may hold
# anything, each must occur exactly once, or a stray copy (say a commented-out older graph) could be
# read in place of the live value.
ONCE = sorted({text for _, before, after, _ in FIELDS for text in (before, after)}
              - {"", "';\n", ";\n", "</style>\n", "</script>\n\n"})
JSON_FIELDS = ("fw_data_json", "bw_data_json", "opt_data_json", "target_kernels_json",
               "embedded_h5_json", "h5_node_maps_json")


def read_fields(page: str) -> dict[str, str]:
    """The value of every template field in a saved viewer page; ValueError if the page is not one."""
    fields, pos = {}, 0
    for name, before, after, which in FIELDS:
        start = page.find(before, pos)
        if start < 0:
            raise ValueError(f"not a TorchGraph viewer page this script knows: no {name} field")
        start += len(before)
        end = page.rfind(after, start) if which == "last" else page.find(after, start)
        if end < 0:
            raise ValueError(f"not a TorchGraph viewer page this script knows: no {name} field")
        fields[name] = page[start:end]
        pos = end + len(after)
    # the CSS bundle's end is its "after" text, which the page body never holds; a second copy (in
    # either bundle) would make the end ambiguous
    css_after = FIELDS[1][2]
    if page.count(css_after) != 1:
        raise ValueError("the page holds the text that ends h5web_bundle_css more than once")
    rest = page.replace(fields["h5web_bundle_css"], "", 1).replace(fields["h5web_bundle_js"], "", 1)
    for text in ONCE:
        if rest.count(text) != 1:
            raise ValueError(f"the page holds {text.strip()!r} {rest.count(text)} times outside the bundles, "
                             "so its values are ambiguous")
    _check_fields(fields)
    return fields


def _check_fields(fields: dict[str, str]) -> None:
    """Refuse values that a misread would produce: each must look like what visualizer.py writes."""
    for name in JSON_FIELDS:
        value = fields[name]
        if "\n" in value:
            raise ValueError(f"{name} spans lines, which visualizer.py never writes")
        try:
            json.loads(value)
        except ValueError as e:
            raise ValueError(f"{name} is not JSON: {e}") from None
    if fields["h5web_enabled"] not in ("true", "false"):
        raise ValueError(f"h5web_enabled is {fields['h5web_enabled'][:40]!r}, not true or false")
    if fields["target_kernels_panel"] not in ("", '    <div id="target-kernels"></div>\n'):
        raise ValueError("target_kernels_panel is not what visualizer.py writes")
    if fields["primary_graph"] not in ("forward", "backward", "optimizer"):
        raise ValueError(f"primary_graph is {fields['primary_graph'][:40]!r}")
    for name, tag in (("h5web_bundle_js", "script"), ("h5web_bundle_css", "style")):
        value = fields[name]
        if value and not (value.startswith(f"<{tag}>") and value.endswith(f"</{tag}>")):
            raise ValueError(f"{name} is not one <{tag}> element")


def refresh(page: str, template: str | None = None) -> str:
    """The saved page's values in the current template."""
    return render_viewer_template(
        template if template is not None else _read(TEMPLATE),
        read_fields(page),
    )


def _read(path: Path) -> str:
    # newline="" keeps a carriage return in a value as it is, where read_text() would turn it into \n
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] in ("-h", "--help"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    # realpath resolves symlinks before it folds "..", so OUT_DIR is the folder the kernel would use,
    # and the folders this run makes are the ones that are really missing
    out_dir, sources = Path(os.path.realpath(argv[0])), [Path(a) for a in argv[1:]]
    # every refusal comes before the first write, so a refused run changes nothing
    names = [src.name.casefold() for src in sources]     # casefold: macOS disks ignore case
    if len(set(names)) < len(names):
        raise SystemExit("two pages share a file name, so one result would overwrite the other")
    # a destination may be one of the saved pages under another name: the same path, a symlink, a hard link
    saved = {src.resolve() for src in sources}
    saved_ids = {(st.st_dev, st.st_ino) for st in map(os.stat, sources)}
    for src in sources:
        dst = out_dir / src.name
        if dst.resolve() in saved or (dst.exists() and (os.stat(dst).st_dev, os.stat(dst).st_ino) in saved_ids):
            raise SystemExit(f"{dst} is one of the saved pages; a saved page is never overwritten")
        if dst.is_dir() and not dst.is_symlink():
            raise SystemExit(f"{dst} is a directory")
    template = _read(TEMPLATE)

    def refreshed(src: Path) -> str:
        old = _read(src)
        try:
            new = refresh(old, template)
        except ValueError as e:
            hint = " (its lines end in CRLF, which visualizer.py never writes)" if "\r\n<title>" in old else ""
            raise SystemExit(f"{src}: {e}{hint}; nothing written") from None
        if read_fields(new) != read_fields(old):
            raise SystemExit(f"{src}: the refreshed page does not hold the same values; nothing written")
        return new

    # Each result is written through rsi_core.io.atomic_path, one page in memory at a time (a
    # whole-model page with embedded H5 data is large). Every page's atomic_path stays open on one
    # ExitStack until every page has been refreshed, and they publish together when it closes; any
    # failure before then removes every temporary file, so a refusal at any page, even one that
    # changed on disk during the run, leaves OUT_DIR as it was. The renames themselves are one per
    # page, not one for the batch: if a rename fails (a full disk, say), the pages renamed before it
    # stay updated.
    made_dirs = [d for d in (out_dir, *out_dir.parents) if not d.exists()]   # deepest first
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with contextlib.ExitStack() as stack:
            for src in sources:
                new = refreshed(src)
                dst = out_dir / src.name
                keep = dst.is_file() and not dst.is_symlink()       # an existing result keeps its mode
                tmp = stack.enter_context(atomic_path(dst, mode=(dst.stat().st_mode & 0o777) if keep else None))
                with open(tmp, "w", encoding="utf-8", newline="") as f:
                    f.write(new)
    except BaseException:
        for d in made_dirs:                 # the folders this run made, if nothing else is in them
            try:
                d.rmdir()                   # fails on a folder that is not empty
            except OSError:
                break
        raise
    for src in sources:                     # only now, so a failed print cannot interrupt the renames
        dst = out_dir / src.name
        print(f"{dst}  ({dst.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
