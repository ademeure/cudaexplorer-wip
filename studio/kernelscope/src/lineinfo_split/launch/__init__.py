"""Launch arithmetic: a kernel's launch arguments resolved from its signature and a launch plan,
with no serve.

The serve's run ops (``serve/run/``) and the plan reader (``plan_file.py``, the CLI's
``--plan-file`` and ``plan-args``) resolve a launch through these same functions, so the CLI and
the serve cannot drift. Nothing here imports ``lineinfo_split.serve``: what only a serve knows (an
imported kernel's captured launch, the build a source was compiled with) reaches
:func:`entry.resolve_entry_args` through the :class:`entry.EntryLookups` the serve hands in.

Modules, in the order a launch resolves:

- ``context``: :class:`PlanContext`, the state a launch resolves against (the serve calls it
  ``_OpConfig``).
- ``refusal`` and ``base``: the refusal envelopes, and the caps and marks every layer shares.
- ``entry``: a kernel name and its cubin or source to ``(args_spec, meta)``.
- ``args``: the ``args`` overrides and the readback budget.
- ``inputs`` and ``roots``: the input model (fills, h5 bindings confined to the allowed roots,
  the allocation cap).
- ``layers``: the plan's layers onto the final spec (tolerances, packs, placement, tensor maps,
  expected outputs).
- ``wire``: a resolved plan to the request-shaped layer the resolvers read.
- ``gpu``: a cubin's arch, a GPU type's SM count and catalog arch, the literal grid, and the
  preflight refusal for a GPU that cannot load the cubin.

This package imports none of its modules eagerly, so ``serve/validate.py`` can take
:class:`PlanContext` and the envelopes from it cheaply.
"""
