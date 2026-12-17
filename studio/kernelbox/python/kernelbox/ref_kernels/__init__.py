"""CUDA reference registry for Core ATen IR ops; :mod:`kernelbox.ref_kernels.registry` is the
per-op surface::

    from kernelbox.ref_kernels import registry

``torch_graph.cuda_ref_kernels`` is a permanent alias with shared module identity, and its
spelling stays the wire vocabulary of the ATen task-module names (``aten_tasks.PUBLIC_PREFIX``),
which are names, not imports. ``aten_tasks`` generates task sources that import this package, so
they need no torchgraph. The registry modules lost their leading underscore on 2026-10-21, so a
task source stored before then (one that imports a registry module by its old name) no
longer runs; nothing in this repo stores or runs one."""
