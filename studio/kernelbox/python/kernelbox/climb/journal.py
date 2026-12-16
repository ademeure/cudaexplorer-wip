"""A climb's working directory. ``climb.json`` is the state (task digest, hidden-input secret,
incumbent, verified candidates), replaced atomically; ``journal.jsonl`` is append-only; ``lock``
serializes state-changing commands. Also ``task/`` (the snapshot every check reads),
``cands/NNNN/`` (0000 is the baseline) and ``cands/xform-<sha>.cubin`` (the input transform),
``ref/<shape>/v<k>.npz`` and ``why/``."""
from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import json
import os

from rsi_core.io import atomic_write_json

STATE = "climb.json"
JOURNAL = "journal.jsonl"
SCHEMA = "kbox-climb-state@1"
RECORD = "kbox-climb-record@1"


class WorkdirError(RuntimeError):
    pass


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Workdir:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)

    def p(self, *parts) -> str:
        return os.path.join(self.path, *parts)

    def exists(self) -> bool:
        return os.path.isfile(self.p(STATE))

    def load(self) -> dict:
        try:
            with open(self.p(STATE)) as f:
                st = json.load(f)
        except FileNotFoundError:
            raise WorkdirError(f"{self.path} holds no climb (no {STATE}): run "
                               "`kbox climb init <task-dir> --workdir W` first") from None
        except ValueError as e:
            raise WorkdirError(f"{self.p(STATE)} is not JSON: {e}") from None
        if st.get("schema") != SCHEMA:
            raise WorkdirError(f"{self.p(STATE)}: schema {st.get('schema')!r}, "
                               f"expected {SCHEMA!r}")
        return st

    def save(self, state: dict) -> None:
        state["schema"] = SCHEMA
        # 0600 (it holds the hidden-input secret) and flushed before the rename
        atomic_write_json(self.p(STATE), state, indent=1, sort_keys=True, create_mode=0o600,
                          mkdir=True)

    @contextlib.contextmanager
    def lock(self):
        os.makedirs(self.path, exist_ok=True)
        fd = os.open(self.p("lock"), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WorkdirError(f"another kbox climb command holds {self.p('lock')}: "
                                   "one command at a time per workdir") from None
            yield
        finally:
            os.close(fd)

    def append(self, record: dict) -> None:
        rec = {"schema": RECORD, "ts": now(), **record}
        line = json.dumps(rec, sort_keys=True, default=str)
        with open(self.p(JOURNAL), "a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())

    def records(self) -> list:
        out = []
        try:
            with open(self.p(JOURNAL)) as f:
                for n, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        out.append({"kind": "corrupt", "line": n})
        except FileNotFoundError:
            pass
        return out

    def cand_dir(self, cid: int) -> str:
        return self.p("cands", "%04d" % cid)

    def ref_file(self, shape: str, vi: int) -> str:
        return self.p("ref", shape, "v%d.npz" % vi)
