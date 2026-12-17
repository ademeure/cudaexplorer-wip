"""The scheduler's operator lines (``floor_shards.operator_line``) and where they belong,
outside the SASS-edit family so ``kernelbox.iterate`` cleans child stderr without an edge into
it; ``sassedit.session`` re-exports these."""
from __future__ import annotations

OPERATOR_PREFIX = "sass_sched: "


def operator_stream_of(stream):
    """The stream an operator line written to ``stream`` belongs on: its ``operator_stream``,
    followed through nested captures, else ``stream``."""
    seen = set()
    while id(stream) not in seen:
        seen.add(id(stream))
        nxt = getattr(stream, "operator_stream", None)
        if nxt is None or nxt is stream:
            break
        stream = nxt
    return stream


def without_operator_lines(text: str) -> str:
    """A child's stderr without its ``sass_sched:`` operator lines, which move to this process's
    operator stream, so an agent's refusal text never carries them."""
    import sys
    keep, ops = [], []
    for line in (text or "").splitlines(keepends=True):
        (ops if line.startswith(OPERATOR_PREFIX) else keep).append(line)
    if ops:
        try:
            out = operator_stream_of(sys.stderr)
            out.write("".join(ln if ln.endswith("\n") else ln + "\n" for ln in ops))
            out.flush()
        except (OSError, ValueError, AttributeError):  # a closed stream: only a log
            pass
    return "".join(keep)
