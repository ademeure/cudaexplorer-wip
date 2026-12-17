"""The system prefixes that the include-scan and parse caches take as fixed, and the environment
variables that turn those caches off, named once so that the caches that read them agree."""
from __future__ import annotations

import os
import sys

#: The system roots whose headers the parse and include-scan caches take as fixed, so they keep
#: no dependency record under them: /usr and this interpreter's prefix, where a venv's
#: pip-installed headers live. Readers look it up when they run (``parse_inputs.SKIP_PREFIXES``
#: or an import inside the function), so that a test that widens it reaches every one of them.
SKIP_PREFIXES = tuple(os.path.realpath(p) + os.sep for p in ("/usr", sys.prefix))

#: The search-path variables that add header directories no argument shows, so no parse or
#: include-scan cache is used while one is set: gcc's and clang's CPATH, C_INCLUDE_PATH,
#: CPLUS_INCLUDE_PATH and OBJC_INCLUDE_PATH, and CUDA_INCLUDE_PATH, which the caches have always
#: treated the same way.
INCLUDE_PATH_ENV = ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH",
                    "CUDA_INCLUDE_PATH")
#: nvcc's own flag variables, which add options to every nvcc run. They matter only where nvcc
#: reads the source: the nvcc dependency memo (depscache.py) and the shared precompiled header,
#: which stands for nvcc's view (clang_setup._public_pch). libclang never reads them.
NVCC_FLAGS_ENV = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")


def cache_bypassed(nvcc: bool = False) -> bool:
    """Whether a search-path variable is set, so no parse or include-scan cache may be used, and with
    ``nvcc`` also one of nvcc's flag variables (the nvcc memo and the shared precompiled header)."""
    return (any(os.environ.get(v) for v in INCLUDE_PATH_ENV)
            or nvcc and any(os.environ.get(v) for v in NVCC_FLAGS_ENV))
