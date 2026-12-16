"""Execution order for scheduler findings shared by the scheduler and its readers."""


def dependency_rows(rule: str | None, i: int, j: int, walk_rule: str | None, note: str | None) -> tuple[int, int]:
    """Return the producer and consumer rows, or their original offsets when given those instead.

    Floors name the producer first. A scoreboard record names the consumer first except for
    an S6 token pair. A single scoreboard row still has no producer (j is negative).
    """
    if rule != "scoreboard":
        return i, j
    # Older records only named the walk rule in their note.
    token = walk_rule == "S6" if walk_rule else "(verify_barriers S6)" in str(note or "")
    return (i, j) if j >= 0 and token else (j, i)
