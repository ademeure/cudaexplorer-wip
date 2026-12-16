"""Triton: load an edited cubin in place of the one Triton built (``kscope_capture.load``).

``CompiledKernel._init_handles`` hands ``self.kernel`` (the cubin bytes) to the driver the first
time a compiled kernel runs, whether it is a fresh build, a disk-cache hit or an in-memory hit. The
wrapper asks the loader about those bytes just before, with the build's compile choices
(specialisation, constexprs, warps, stages), and puts the edited bytes in ``self.kernel`` when an
entry matches. ``asm["cubin"]`` keeps the bytes Triton built. A kernel compiled before the loader
started but not yet run is swapped at its first run too. When a Triton entry is loaded and
``self.kernel`` is not a cubin's bytes, the Triton version holds its binary where the loader does
not look, so the kernel is refused rather than run as built. Checked with Triton 3.7.1 and 3.8.0.
"""
from __future__ import annotations

NAME = "triton"
#: the compile options the bundle records beside the specialisation (load.TRITON_KEYS)
_OPTION_KEYS = ("num_warps", "num_ctas", "num_stages", "maxnreg", "enable_fp_fusion", "shared")


def build_choices(kernel) -> dict | None:
    """A compiled kernel's compile choices in the bundle's terms, or None if they cannot be read
    (the loader then compares code only)."""
    from .. import assemble
    from .triton import _md, spec_options
    try:
        md = _md(kernel.metadata)
        out = {k: assemble.json_safe(md[k]) for k in _OPTION_KEYS if k in md}
        out.update(spec_options(kernel.src))
        return out
    except Exception:            # noqa: BLE001 - unknown choices are not compared
        return None


def _name(kernel) -> str:
    try:
        return str(getattr(kernel, "name", None) or kernel.metadata.name)
    except Exception:            # noqa: BLE001
        return "?"


def _is_cuda(kernel) -> bool:
    target = getattr(getattr(kernel, "metadata", None), "target", None)
    return getattr(target, "backend", "cuda") == "cuda"


def install(get_loader) -> str:
    from triton.compiler import compiler as tc
    CK = tc.CompiledKernel
    orig = CK.__dict__["_init_handles"]
    if getattr(orig, "_kscope_load", False):
        return "already installed"

    def _init_handles(self):
        if getattr(self, "module", None) is None and not getattr(self, "_kscope_swapped", False):
            loader = get_loader()
            if loader is not None and loader.has(NAME) and _is_cuda(self):
                built = getattr(self, "kernel", None)
                if not (isinstance(built, (bytes, bytearray)) and bytes(built[:4]) == b"\x7fELF"):
                    from ..load import LoadMismatch
                    raise LoadMismatch(
                        f"kscope_capture: Triton's compiled kernel {_name(self)} holds "
                        f"{type(built).__name__} where the loader reads the cubin's bytes "
                        "(CompiledKernel.kernel), so it cannot be checked against the edits in "
                        f"{loader.where}. This Triton version keeps its binary elsewhere; run "
                        "without the load directory")
                edited = loader.swap(NAME, bytes(built), triton=build_choices(self))
                if edited is not None:
                    self.kernel = edited
                    self._kscope_swapped = True
        return orig(self)

    _init_handles._kscope_load = True
    _init_handles._kscope_orig = orig
    _init_handles.__wrapped__ = orig
    CK._init_handles = _init_handles
    import triton
    return f"triton {getattr(triton, '__version__', '?')}: CompiledKernel._init_handles loader"


def uninstall() -> None:
    from triton.compiler import compiler as tc
    cur = tc.CompiledKernel.__dict__.get("_init_handles")
    if getattr(cur, "_kscope_load", False):
        tc.CompiledKernel._init_handles = cur._kscope_orig
