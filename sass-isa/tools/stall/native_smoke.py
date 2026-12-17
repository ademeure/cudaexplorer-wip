"""Check native library compatibility."""

from __future__ import annotations

def libraries() -> list:
    """(name, loaded, line) for each native walk library."""
    import cfgwalk_native
    import sass_rw  # noqa: F401 -- the modules sassrw_native's stamp reads
    import sassrw_native
    import stallwalk_native
    import verify_barriers
    out = []
    for name, (lib, why), path, sha in (
            ("libstallwalk", stallwalk_native.LIB.load(), stallwalk_native.LIB.path(),
             stallwalk_native.CRATE / "REF_SHA"),
            ("libcfgwalk", cfgwalk_native.library(verify_barriers), cfgwalk_native.lib_path(),
             cfgwalk_native.CRATE / "REF_SHA"),
            ("libsassrw", sassrw_native.load_status(), sassrw_native.lib_path(),
             sassrw_native._CRATE_DIR / "REF_SHA")):
        stamp = sha.read_text().strip()[:12] if sha.is_file() else "?"
        line = (f"{name}: loaded and stamped {stamp} ({path})" if lib is not None
                else f"{name}: NOT LOADED, so its walks would run in Python: {why}")
        out.append((name, lib is not None, line))
    return out
