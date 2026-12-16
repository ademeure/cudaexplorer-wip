"""A gpu_type the installation does not know is refused, not built for the serve's own arch."""
from lineinfo_split import kbox_client
from lineinfo_split.serve import validate


def no_catalog(monkeypatch, cpu_only=True):
    # A CPU-only studio never has a cached catalog.
    from rsi_core import serve_mode
    monkeypatch.setattr(kbox_client, "cached_probe", lambda: {})
    monkeypatch.setattr(serve_mode, "cpu_only", lambda: cpu_only)


def test_known_labels_resolve_without_a_catalog(monkeypatch):
    no_catalog(monkeypatch)
    assert validate._named_gpu_arch("L4", "request's gpu_type") == ("sm_89", None)
    assert validate._named_gpu_arch("H100", "request's gpu_type") == ("sm_90a", None)


def test_unknown_labels_are_refused_with_the_choices(monkeypatch):
    no_catalog(monkeypatch)
    for typo in ("L44", "l4", "NOPE"):
        arch, why = validate._named_gpu_arch(typo, "request's gpu_type")
        assert arch is None
        assert repr(typo) in why and "L4" in why and "B200" in why


def test_a_gpu_studio_without_its_catalog_builds_for_its_own_arch(monkeypatch):
    # Its KernelBox can name a local board the in-tree catalog lacks, and (None, None) means the
    # serve's own arch. A standard label typed in the wrong case is still refused.
    no_catalog(monkeypatch, cpu_only=False)
    assert validate._named_gpu_arch("sm_75", "request's gpu_type") == (None, None)
    arch, why = validate._named_gpu_arch("l4", "request's gpu_type")
    assert arch is None and "'l4'" in why and "L4" in why and "B200" not in why
