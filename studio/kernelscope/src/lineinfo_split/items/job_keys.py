"""Pending run lookup through the native, transactionally maintained head index."""
import json
from . import reading

HEAD = "run_jobs"


def lookup(data_dir,rid,actor):
    with reading(data_dir) as db:
        row = db.execute("SELECT k.kernel,k.rid,h.document FROM job_keys k "
            "JOIN heads h ON h.kernel=k.kernel AND h.name='run_jobs' "
            "WHERE k.actor IS ? AND k.lookup=? "
            "ORDER BY k.direct DESC,k.updated_ns DESC,k.kernel,k.rid LIMIT 1", (actor,rid)).fetchone()
    if row is None:
        return None
    kernel,record_id,raw = row
    return kernel,json.loads(raw)['jobs'][record_id]



def live_names(data_dir: str) -> set:
    """The names queued or running jobs protect from version retention."""
    from . import heads
    out = set()
    for kernel in sorted(heads.read_all(data_dir, HEAD)):
        for row in (heads.read(data_dir, kernel, HEAD).get("jobs") or {}).values():
            if isinstance(row, dict) and row.get("ended_ns") is None and row.get("name"):
                out.add(row["name"])
    return out
