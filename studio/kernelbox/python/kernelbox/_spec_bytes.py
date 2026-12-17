"""An output spec's element count without torch. The worker's ``_spec_parse`` and the MCP router's
submit-time checks (``_run_returns._spec_static_size``, ``mcp/validate.py``) read counts with these, so a
count the router admits is one the worker reads the same way."""
from __future__ import annotations


# A sanity rail on count literals, which reach here from agent specs before any materializer:
# without it ``"randn;n=999999M"`` OOMs the container. The real ceiling is ``one_off_run``'s
# byte cap, which knows the dtype; ``1 << 30`` refused legitimate multi-GiB uint8 buffers, so
# the rail is ``1 << 33`` elements.
_MAX_N_VALUE = 1 << 33


def _check_n_value(n, source, where="_parse_n_value"):
    """Bound one parsed count, from the literal parser or an expression: ``"float32;n=10**12"``
    used to skip the cap ``"n=1000000000000"`` hit."""
    if n < 0:
        raise ValueError(
            f"{where}: n must be non-negative; got {n} from {source!r}.")
    if n > _MAX_N_VALUE:
        raise ValueError(
            f"{where}: n={n} (from {source!r}) exceeds cap {_MAX_N_VALUE} "
            "elements. Use a smaller count; the byte ceiling for a run is "
            "the aggregate output cap.")
    return n


def _literal_count(s: str) -> int:
    """A count literal like '1024', '4k' or '1M', unbounded; ValueError when it is not one."""
    s = s.strip()
    if s.endswith(("k", "K")):
        return int(s[:-1]) * 1024
    if s.endswith(("m", "M")):
        return int(s[:-1]) * 1024 * 1024
    return int(s)


def _parse_n_value(s):
    """An element count like '1024', '4k', '1M'; ValueError when negative or over _MAX_N_VALUE."""
    return _check_n_value(_literal_count(s), s.strip())


def check_literal_count(spec, *, label: str) -> None:
    """The worker's count rail on a spec's literal ``n=``, at submit, in the worker's words. A count the
    worker resolves from its context (an expression) passes here, for the worker to check."""
    for part in str(spec).split(";")[1:]:
        part = part.strip()
        if not part.startswith("n="):
            continue
        try:
            _literal_count(part[2:])
        except ValueError:
            continue
        try:
            _parse_n_value(part[2:])
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from None
