"""libidwalk's public names, for the units that read a verifier identity or ship and check the library
(docs/PUBLIC_API.md). The loader and the wire format stay in rsi_core._idwalk, which rsi_core.identity
calls; the test suites' conftests read this module through sys.modules and call its mismatches_said.

- ``Unusable``: raised by the first walk or hash, and so by every verdict lookup that needs the
  verifier identity, when libidwalk is missing, cannot be loaded, has another ABI or was built from
  other sources. Its text names the fix (``FIX``, or ``FIX_LOADED`` once this process opened one).
- ``ShadowMismatch``: what a walk or hash raises under ``RSI_IDWALK_NATIVE=shadow-strict`` when the
  native and Python answers differ: a BaseException, so no ``except Exception`` reads it as an
  ordinary failure (LEGACY, with the modes). ``take_mismatches()``: the texts of those made in
  this process since the last call, and forget them. The test suites' conftests drain the same
  record through ``mismatches_said(session=None)``, failing a test or run even when a thread, a Future
  or a handler caught the exception, within the documented limits that ShadowMismatch's docstring
  and core/native/idwalk/README.md list (another process's mismatch; a plain serial pytest run only).
- ``library()``: the checked library, or Unusable; ``crate_dir()``: core/native/idwalk, where
  ``make idwalk-native`` builds it; ``clear_cache()``: forget the checks made so far (tests).
"""
from ._idwalk import (FIX, FIX_LOADED, ShadowMismatch, Unusable, clear_cache, crate_dir, library,
                      mismatches_said,
                      take_mismatches)

__all__ = ["FIX", "FIX_LOADED", "ShadowMismatch", "Unusable", "clear_cache", "crate_dir", "library",
           "mismatches_said", "take_mismatches"]
