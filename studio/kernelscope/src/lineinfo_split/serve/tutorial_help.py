"""Show the examples that actually belong to this workspace, using the installer's manifest."""
from __future__ import annotations

BRIEF = ("The starter gallery and the examples installed here. Read the installed source with "
         "artifact_slice. Build and compare without a GPU. Use a GPU to collect your own results.")


def tutorials_reply(handler, name: str | None) -> tuple[int, dict]:
    """Report only installed copies as readable. The user's copy may contain edits."""
    from .. import starting_kernels as starters
    from ..tutorial_tour import load_tour
    from ..versions import artifact_claimed
    from .validate import refuse

    try:
        # a retired row is an older workspace's copy, which no install brings back
        rows = [row for row in starters.rows() if not row.guest and not row.retired]
        titles = {r["name"]: r["title"] for r in load_tour()["tutorials"]}
    except (OSError, ValueError):
        return refuse(400, "request", "no_tour", "The starter gallery is unreadable.",
                      hint="Reinstall the studio from a complete checkout.")
    # Accept tutorial IDs from older prompts. Always return the actual workspace name.
    aliases = {r.source.name: r.name for r in rows if r.source and r.source.parent.name == "tutorial"}
    name = aliases.get(name, name)
    known = [row.name for row in rows]
    if name is not None and name not in known:
        return refuse(400, "request", "unknown_tutorial", f"There is no example named {name!r}.",
                      hint="Choose one of " + ", ".join(known), detail={"known": known})
    data = getattr(getattr(handler, "server", None), "data_dir", None)
    record = (starters.read_record(data) or {}) if data else {}
    done = set(record.get("done", []))
    tutorials, missing = [], []
    for order, row in enumerate(rows, 1):
        if name and name != row.name:
            continue
        title = row.name.removeprefix("demo_").removeprefix("start_").replace("_", " ")
        item = {"name": row.name, "order": order, "title": title}
        if row.template:
            item["template"] = row.template
        else:
            root = "studio/kernelscope/demos/" + row.source.relative_to(starters.DEMOS).as_posix()
            item["source"] = root if row.builds else f"{root}/{row.source.name}.cu"
            item["title"] = titles.get(row.source.name, title)
        if row.name in done and artifact_claimed(data, row.name):
            item["read"] = {"tool": "artifact_slice", "args": {"name": row.name, "fields": ["orig_source"]}}
            tutorials.append(item)
        else:
            item["why"] = "Unavailable on this target." if row.name in record.get("failed", []) else (
                "No installed example with this name in this workspace.")
            missing.append(item)
    from .kernel_templates import TEMPLATES
    gallery = [k for k, v in TEMPLATES.items() if v.get("tutorial")]
    out = {"ok": True, "topic": "tutorials", "tutorials": tutorials, "missing": missing,
           "gallery": {"templates": gallery,
                       "make": {"tool": "kernel_new", "args": {"name": "<name>", "template": "<template>"}}},
           "next": "Use an installed example's read request to inspect its source. Every tutorial, "
                   "installed or not, is a kernel_new template in gallery. See docs/examples.md."}
    if missing:
        out["install"] = ("For a local studio, stop the server and repeat the same local.py command "
                          "with --demos. The installer respects edits and deletions. Some examples "
                          "require a different target.")
    return 200, out
