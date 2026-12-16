"""Verbs another package lends the SASS editor's command line (``kbox sass``).

The editor (:mod:`kerneltools.sassedit`) runs on a CPU. A verb that needs more, such as ``ab``,
the guarded A/B benchmark that runs on a GPU, lives in KernelBox (``kernelbox/sass_ab.py``),
and the ``kernelbox`` package registers it here when it is imported. So every KernelBox entry
point runs it: ``kbox sass``, ``python -m kernelbox.sassedit``, ``python -m
kernelbox.sass_workflow`` and the batch plans they run. A process where nothing registered a
verb still lists it with its help text, and refuses to run it with a reason that names where it
lives. The same package lends the entry script that the editor's project guides name
(``lend_workflow_script``). Stdlib only; nothing here imports the editor or the verb's code."""
from __future__ import annotations

#: the verbs the editor lists but has no code for: another package must lend each one
LENT_VERBS = ("ab",)

#: verb name -> the loader the editor calls when it builds a parser; the loader returns
#: ``(add_args, run)``: ``add_args(parser)`` adds the verb's arguments and ``run(args)`` runs the
#: parsed verb and returns its exit code
VERBS: dict = {}


#: what the package that lends the verbs lends with them: "workflow_script", the entry script a
#: project guide tells people to run (KernelBox lends kernelbox/sass_workflow.py, which runs every
#: verb, the lent ones included); absent, the library's own (kerneltools/sass_workflow.py), which
#: refuses the lent verbs
LENT_ENTRIES: dict = {}


def register_verb(name: str, load) -> None:
    """Lend the editor verb ``name``. ``load()`` runs each time a parser is built and imports the
    verb's code then, so registering at import costs nothing."""
    VERBS[name] = load


def lend_workflow_script(path) -> None:
    """Name the entry script that the project guides the editor writes tell people to run. The
    package that lends the verbs lends its entry with them, so a guide's command lines run every
    verb its process had."""
    LENT_ENTRIES["workflow_script"] = path


def workflow_script(default):
    """The entry script a project guide names: the lent one, else ``default`` (the library's)."""
    return LENT_ENTRIES.get("workflow_script", default)


def needs_lending(plan, root=None) -> list:
    """The lent verbs a batch plan's steps run, sorted, nested plans included. A step's verb is its
    first word that is not an option. A nested ``batch`` step's plan file is read from ``root``,
    the batch's working directory, as the process that runs it reads it, and each file once, so a
    plan that names itself ends here. One that cannot be read, or is not a regular file, fails the
    same way in any process, so it adds nothing. A resident pool worker is promised only the
    editor's own verbs, so the pool sends a plan that runs a lent verb to a batch process instead,
    which has every verb its entry point lent."""
    found, seen, todo = set(), set(), [plan]
    while todo:
        current = todo.pop()
        steps = current.get("steps") if isinstance(current, dict) else None
        for step in steps if isinstance(steps, list) else ():
            args = step.get("args") if isinstance(step, dict) else None
            if not isinstance(args, list):
                continue
            words = [str(a) for a in args]
            at = next((i for i, w in enumerate(words) if not w.startswith("-")), None)
            verb = words[at] if at is not None else None
            if verb in LENT_VERBS:
                found.add(verb)
            elif verb == "batch":
                path = _nested_plan_path(words[at + 1:], root)
                if path is not None and path not in seen:
                    seen.add(path)
                    nested = _read_plan(path)
                    if isinstance(nested, dict):
                        todo.append(nested)
    return sorted(found)


def _nested_plan_path(words: list, root):
    """The plan file a ``batch`` step's words name, parsed as the editor's ``batch`` verb parses
    them (one positional and ``--report VALUE``, abbreviations and ``--`` included), resolved from
    ``root``; None when they do not parse."""
    import argparse
    import os

    class _Quiet(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError(message)

    parser = _Quiet(add_help=False)
    parser.add_argument("plan")
    parser.add_argument("--report")
    try:
        ns, _rest = parser.parse_known_args(words)
    except ValueError:
        return None
    return os.path.realpath(os.path.join(os.fspath(root or "."), ns.plan))


def _read_plan(path: str):
    import json
    import os
    import stat
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None                 # a FIFO or a device would block the caller
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
