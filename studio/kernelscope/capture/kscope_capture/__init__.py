"""kscope_capture: send DSL-built cubins to KernelScope.

Every fresh Triton, CuTe DSL or cuTile build becomes an import bundle (``import-bundle@1``): the
cubin as built, the Python files its line table names, the IR stages and launch facts, shown from
Python line to SASS row and followed across rebuilds. Three ways in (``README.md``)::

    python -m kscope_capture run my_script.py args…    # no code change
    import kscope_capture; kscope_capture.enable()     # one line
    kscope-capture push kernel.cubin --source mm.py --subject mine.gemm

Bundles go to ``KSCOPE_URL`` (+ ``KSCOPE_AUTH``) or ``KSCOPE_SINK=<dir>``. A capture never raises
into the user's program (one warning per subject on stderr). The first launch of each cubin is
recorded as ``import-launch@1`` after its bundle (``KSCOPE_LAUNCH=first|all|off``). Contract:
``studio/kernelscope/docs/IMPORT_BINARY.md`` §3-§5, §8.2-§8.4. Standard library only.

The loader (``KSCOPE_LOAD=<dir>``, ``run --load <dir>``, ``enable(load=<dir>)``) runs a SASS edit
exported from KernelScope in the program itself: each Triton or CuTe DSL kernel that matches an
edit's base loads the edited cubin, and one the edit names but no longer matches is refused
(:mod:`kscope_capture.load`). It works with or without capture.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import os
import sys
import threading

__version__ = "0.2.0"

HOOKS = {
    "triton": ("triton", "kscope_capture.hooks.triton"),
    "cutedsl": ("cutlass.base_dsl.compiler", "kscope_capture.hooks.cutedsl"),
    # cuda.tile itself: its _compile loads at the first compile, too late to wrap the launch
    "cutile": ("cuda.tile", "kscope_capture.hooks.cutile"),
}

#: the hooks that load an edited cubin in place of the built one (kscope_capture.load)
LOAD_HOOKS = {
    "triton": ("triton", "kscope_capture.hooks.triton_load"),
    # dsl.py imports compiler.py; the hook wraps Compiler.jit and BaseDSL.compile_and_jit
    "cutedsl": ("cutlass.base_dsl.dsl", "kscope_capture.hooks.cutedsl_load"),
}

_rt = None
_loader = None
_installed: dict[str, str] = {}
_load_installed: dict[str, str] = {}
_lock = threading.RLock()


def get_runtime():
    """The active :class:`~kscope_capture.runtime.Runtime`, or None."""
    return _rt


def get_loader():
    """The active :class:`~kscope_capture.load.Loader`, or None."""
    return _loader


def _install(dsl: str) -> None:
    trigger, hook_mod = HOOKS[dsl]
    with _lock:
        if dsl in _installed or _rt is None:
            return
        try:
            what = importlib.import_module(hook_mod).install(get_runtime)
        except Exception as e:   # noqa: BLE001 - a broken hook must not break the import
            from .runtime import say
            say(f"{dsl}: hook not installed: {type(e).__name__}: {e}")
            what = f"{dsl}: not installed"
        _installed[dsl] = what
        if _rt is not None and _rt.verbose:
            from .runtime import say
            say(f"hooked {what}")


def _install_load(dsl: str) -> None:
    """Install a DSL's load hook. One that fails stops the import: the program would otherwise
    run the kernel it built where an edit was asked for."""
    trigger, hook_mod = LOAD_HOOKS[dsl]
    with _lock:
        if dsl in _load_installed or _loader is None or not _loader.has(dsl):
            return
        try:
            what = importlib.import_module(hook_mod).install(get_loader)
        except Exception as e:   # noqa: BLE001
            from .load import LoadError
            raise LoadError(f"{dsl}: the loader cannot hook this {dsl} version, so the edits in "
                            f"{_loader.where} cannot be loaded ({type(e).__name__}: {e})") from e
        _load_installed[dsl] = what
        if _rt is not None and _rt.verbose:
            from .runtime import say
            say(f"hooked {what}")


def _pending_installs(name: str) -> list:
    """The hook installers module ``name``'s import arms now."""
    out = [lambda d=d: _install(d) for d, (trig, _) in HOOKS.items()
           if trig == name and d not in _installed and _rt is not None]
    out += [lambda d=d: _install_load(d) for d, (trig, _) in LOAD_HOOKS.items()
            if trig == name and d not in _load_installed and _loader is not None
            and _loader.has(d)]
    return out


def _on_swap(sha: str, entry) -> None:
    """A program cubin was replaced: its launches are not the captured cubin's, so the launch
    recorder drops it (``LaunchCapture._pending``) and says so once."""
    rt = _rt
    lc = getattr(rt, "_launches", None) if rt is not None else None
    if lc is None:
        return
    with lc._lock:
        lc._refresh()
    rt.warn_once(entry.subject, "loaded", "launches of this kernel are not recorded while the "
                 "edited cubin runs in its place")


class _PostImport(importlib.abc.MetaPathFinder):
    """Install a DSL's hooks right after its module is first imported (enable() imports no DSL)."""

    def find_spec(self, name, path=None, target=None):
        if not _pending_installs(name):
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        if loader is None or not hasattr(loader, "exec_module"):
            return None
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            for install in _pending_installs(name):
                install()

        # wrap this spec's own loader in place, keeping everything else it offers
        try:
            loader.exec_module = exec_module
        except (AttributeError, TypeError):
            return None
        return spec


_finder = _PostImport()


def enable(sink=None, *, load=None, capture: bool = True,
           dsls=("triton", "cutedsl", "cutile"), sync: bool = False,
           verbose: bool | None = None):
    """Start capturing (``sink`` defaults to ``KSCOPE_SINK`` / ``KSCOPE_URL``; ``capture=False``
    looks for none) and, with ``load`` (default ``KSCOPE_LOAD``), loading the edited cubins in
    that directory; imported DSLs are hooked now, the rest on import; a second call replaces the
    sink. Returns the runtime, or None when capture is off. A load directory that cannot be used
    raises :class:`~kscope_capture.load.LoadError`."""
    global _rt, _loader
    from .runtime import Runtime, say
    from .sinks import SinkError, sink_from_env
    load = load if load is not None else (os.environ.get("KSCOPE_LOAD") or None)
    loader = None
    if load and not (_loader is not None and _loader.where == os.path.abspath(
            os.path.expanduser(load))):
        # the same directory again keeps the running loader: what it swapped stays known
        from .load import Loader
        loader = Loader.from_dir(load)
    if sink is None and capture:
        try:
            sink = sink_from_env()
        except SinkError as e:
            say(f"capture is off: {e}")
        except Exception as e:   # noqa: BLE001 - a bad setting never stops the program
            say(f"capture is off: {type(e).__name__}: {e}")
        else:
            if sink is None and loader is None:
                say("capture is off: set KSCOPE_URL (with KSCOPE_AUTH) or KSCOPE_SINK")
    if sink is None and loader is None and not (load and _loader is not None):
        return None
    with _lock:
        if loader is not None:
            prev = _loader
            loader.on_swap = _on_swap
            _loader = loader
            try:
                for dsl, (trigger, _) in LOAD_HOOKS.items():
                    if trigger in sys.modules:
                        _install_load(dsl)
            except BaseException:
                _loader = prev           # a hook that cannot be installed leaves the old state
                loader.close()
                raise
            if prev is not None:
                prev.close()
        if sink is not None:
            if _rt is not None:
                _rt.close()
            _rt = Runtime(sink, sync=sync, verbose=verbose)
            for dsl in dsls:
                if HOOKS[dsl][0] in sys.modules:
                    _install(dsl)
        if _finder not in sys.meta_path:
            sys.meta_path.insert(0, _finder)
    return _rt if sink is not None else None


def disable() -> None:
    """Stop capturing and loading, and unhook every DSL. Queued bundles are still sent."""
    global _rt, _loader
    with _lock:
        rt, _rt = _rt, None
        loader, _loader = _loader, None
        if _finder in sys.meta_path:
            sys.meta_path.remove(_finder)
        for table, installed in ((HOOKS, _installed), (LOAD_HOOKS, _load_installed)):
            for dsl in list(installed):
                try:
                    importlib.import_module(table[dsl][1]).uninstall()
                except Exception:    # noqa: BLE001
                    pass
                del installed[dsl]
    if loader is not None:
        loader.close()
    if rt is not None:
        rt.close()


def hooks() -> dict[str, str]:
    """What is hooked, in words (a load hook as ``<dsl>.load``)."""
    return {**_installed, **{f"{d}.load": w for d, w in _load_installed.items()}}
