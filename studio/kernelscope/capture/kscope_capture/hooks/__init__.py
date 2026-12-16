"""One module per DSL. Each has ``install(get_runtime) -> str`` (what it
hooked, in words) and ``uninstall()``. ``kscope_capture.enable`` installs a
hook when the DSL's module is first imported."""
