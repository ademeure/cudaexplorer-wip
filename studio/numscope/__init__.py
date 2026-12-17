"""numscope — a numerical microscope for kernel accuracy.

Compares a candidate result against higher-precision references and reports an IEEE-754
error taxonomy (spurious or missing inf/NaN, sign flips, flushes) separately from
rounding, dtype-aware ULP distributions, error by input/output regime, and several
references side by side (mpmath golden, fp64, fp32, bf16) so each dtype's precision
floor sits next to the candidate.

Entry points: compare_outputs / compare_files (output bundles, or .h5/.npz/.npy files
from kernelbox), profile_op / profile_arrays / profile_binary / profile_candidates /
profile_reduction / profile_sweep (self-contained profiles against an mpmath golden) and
save_html. Every report also has .render(), .summary() / .to_dict() and .diagnose().
A KernelBox registry op against its own aten reference: kernelbox.registry_ref.

The core needs only numpy and imports nothing from the repo at load but rsi_core, where it is
installed; torch, mpmath, h5py and tg_opdump load lazily, and nothing here imports KernelBox.
numscope compares arrays only: where the candidate ran is the caller's concern.
"""

from __future__ import annotations

# rsi_core first where it is installed (numscope needs only numpy), so that its import watch sees
# how each module loaded after it was made and rsi_core.identity.code() can name those modules
# exactly (core/rsi_core/_import_watch.py)
try:
    import rsi_core  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "rsi_core":
        raise         # rsi_core is there but broken

from numscope.metrics import (
    CATEGORIES,
    CATEGORY_COLORS,
    CATEGORY_DESCRIPTIONS,
    PATHOLOGY_CATEGORIES,
    ULP_THRESHOLDS,
    DtypeParams,
    ErrorSpectrum,
    ExactComparison,
    FLUSH_SUBNORMAL_TO_ZERO,
    FLUSH_TO_ZERO,
    bf16_rne_bits,
    bf16_rne_mismatch,
    compare_arrays,
    compare_exact,
    dtype_params,
    is_float_dtype,
    round_to_dtype,
    signed_ulp_error,
    to_float64,
    to_int64,
    ulp_error,
    ulp_size,
)
from numscope.references import (
    MPMATH_FUNCS,
    available_golden,
    dtype_reference,
    golden,
    has_golden,
)
from numscope.sampling import (
    SampleSpec,
    broad_spectrum,
    critical_points,
    linear_range,
    special_values,
)
from numscope.report import (
    AccuracyReport,
    profile_arrays,
    profile_candidates,
    profile_op,
    profile_reduction,
    profile_sweep,
)
from numscope.binary import (
    BinaryReport,
    available_binary_golden,
    binary_axis,
    golden_binary,
    has_binary_golden,
    profile_binary,
)
from numscope.outputs import MultiOutputReport, compare_outputs
from numscope.ingest import compare_files, load_bundle
from numscope.html import json_safe, save_html, to_html, to_html_binary, to_html_multi

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # metrics
    "CATEGORIES",
    "CATEGORY_COLORS",
    "CATEGORY_DESCRIPTIONS",
    "PATHOLOGY_CATEGORIES",
    "ULP_THRESHOLDS",
    "DtypeParams",
    "ErrorSpectrum",
    "ExactComparison",
    "FLUSH_SUBNORMAL_TO_ZERO",
    "FLUSH_TO_ZERO",
    "bf16_rne_bits",
    "bf16_rne_mismatch",
    "compare_arrays",
    "compare_exact",
    "dtype_params",
    "is_float_dtype",
    "round_to_dtype",
    "signed_ulp_error",
    "to_float64",
    "to_int64",
    "ulp_error",
    "ulp_size",
    # references
    "MPMATH_FUNCS",
    "available_golden",
    "dtype_reference",
    "golden",
    "has_golden",
    # sampling
    "SampleSpec",
    "broad_spectrum",
    "critical_points",
    "linear_range",
    "special_values",
    # report
    "AccuracyReport",
    "profile_arrays",
    "profile_candidates",
    "profile_op",
    "profile_reduction",
    "profile_sweep",
    # binary
    "BinaryReport",
    "available_binary_golden",
    "binary_axis",
    "golden_binary",
    "has_binary_golden",
    "profile_binary",
    # multi-output (reference vs user kernel, N-in/M-out)
    "MultiOutputReport",
    "compare_outputs",
    "compare_files",
    "load_bundle",
    # html
    "json_safe",
    "save_html",
    "to_html",
    "to_html_binary",
    "to_html_multi",
]
