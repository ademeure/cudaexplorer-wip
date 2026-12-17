"""Publish one plan into a private pair; the controller owns activation and retry."""
from __future__ import annotations

import contextlib
import os
import shutil
import stat
import time

from rsi_core.io import LockBusy, locked

from .. import catalog_heads, items, versions
from ..nofollow import open_nofollow
from ..items.event_keys import SEQ_HEAD, SEQ_KERNEL
from .plan import KIND_ORDER, Plan
from .source import is_plain_file, read_json

_BATCH = 2000


class DestinationError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@contextlib.contextmanager
def lease(*roots: str):
    """Only one carry-over can own either destination root, including while reading its source."""
    with contextlib.ExitStack() as stack:
        for directory in sorted(set(roots)):
            parent, name = os.path.split(directory)
            try:   # 0600: another user who could open the lock could hold it
                stack.enter_context(locked(os.path.join(parent, f".{name}.carryover"), blocking=False,
                                           mode=0o600))
            except LockBusy as exc:
                raise DestinationError("destination_busy", "another carry-over owns this destination") from exc
        yield


def claim(data_dir, workdir):
    for top in (data_dir, workdir):
        os.makedirs(os.path.dirname(top), mode=0o700, exist_ok=True)
        _plain_dir(top)
        if os.listdir(top):
            raise DestinationError("destination_not_empty", "a carry-over needs an empty private pair")


def _plain_dir(path):
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        os.mkdir(path, 0o700)
        return
    if not stat.S_ISDIR(mode):
        raise DestinationError("destination_not_dir", f"{path} is not a plain directory")


def _copy(source, dest):
    with os.fdopen(open_nofollow(source, os.O_RDONLY | os.O_NONBLOCK), "rb") as src:
        before = os.fstat(src.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise DestinationError("source_not_file", "a planned source is not a regular file")
        fd = open_nofollow(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as out:
            shutil.copyfileobj(src, out)
            os.fchmod(out.fileno(), 0o600 | (before.st_mode & stat.S_IXUSR))
        after = os.fstat(src.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise DestinationError("carryover_source_changed", "a source file changed during copying")
    os.utime(dest, ns=(before.st_atime_ns, before.st_mtime_ns))
    return before.st_size


class Writer:
    def __init__(self, data_dir: str, workdir: str, plan: Plan):
        self.data, self.work, self.plan, self.report = data_dir, workdir, plan, plan.report

    def relocated(self, value):
        """Rebase stored paths inside the old pair; external source paths keep their meaning."""
        if isinstance(value, str) and os.path.isabs(value):
            for key, dest in self.plan.published.items():
                source = self.report.pair['from'][key]
                if value == source or value.startswith(source + os.sep):
                    return dest + value[len(source):]
        if isinstance(value, dict):
            return {k: self.relocated(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.relocated(v) for v in value]
        return value

    def target(self, root, rel):
        if root not in ("data", "work") or any(p in ("", ".", "..") for p in rel.split('/')):
            raise DestinationError("bad_destination", "a planned destination is not relative to its pair")
        parent = self.data if root == "data" else self.work
        for component in rel.split('/')[:-1]:
            parent = os.path.join(parent, component)
            _plain_dir(parent)
        return os.path.join(parent, rel.split('/')[-1])

    def files(self, entries, kernel=None):
        for root, rel, source in entries:
            dest = self.target(root, rel)
            if source in self.plan.symlinks:
                if os.readlink(source) != self.plan.symlinks[source]:
                    raise DestinationError("carryover_source_changed", "an authored link changed after planning")
                target = self.plan.link_targets[source]
                os.symlink(target, dest)
                self.report.files['symlinks'] += 1
                self.report.files['copied_bytes'] += len(os.fsencode(target))
            else:
                self.report.files['copied_bytes'] += _copy(source, dest)

    def generated(self, entries, kernel=None):
        for root, rel, data in entries:
            dest = self.target(root, rel)
            if isinstance(data, os.PathLike):
                self.report.files['copied_bytes'] += _copy(data, dest)
            else:
                fd = open_nofollow(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as out:
                    out.write(data)

    def kernels(self):
        names = sorted(self.plan.kernels)
        ordered = sorted(names, key=lambda n: (self.plan.kernels[n].picker is None,
                                               self.plan.kernels[n].picker_order, n))
        base = time.time_ns()
        for i, name in enumerate(ordered):
            state = self.plan.kernels[name]
            items.heads.claim(self.data, name)
            self.files(state.files, kernel=name)
            self.generated(state.generated, kernel=name)
            refs = {}
            if state.picker is not None:
                refs[(name, catalog_heads.PICKER)] = {"row": self.relocated(state.picker), "ns": base + i}
            for key, value in ((catalog_heads.META, state.meta), ("actors", state.actors), ("positions", state.positions)):
                if value:
                    refs[(name, key)] = value
            if refs:
                with items.heads.updates(self.data, list(refs)) as docs:
                    for ref, value in refs.items():
                        docs[ref].clear()
                        docs[ref].update(value)

    def items(self):
        for kind in KIND_ORDER:
            records = self.plan.items[kind]
            for at in range(0, len(records), _BATCH):
                batch = records[at:at + _BATCH]
                items.publish_many(self.data, batch)
                for rec in batch:
                    for value in rec['files'].values():
                        self.report.files['item_files'] += 1
                        self.report.files['item_file_bytes'] += (os.stat(value, follow_symlinks=False).st_size
                            if isinstance(value, os.PathLike) else len(value))

    def aliases(self) -> None:
        """The kernels' aliases, current pointers and ref configs (versions.set_aliases stores each
        as its kernel's head does), after the versions they name are published."""
        for name in sorted(self.plan.kernels):
            st = self.plan.kernels[name]
            if st.aliases:
                versions.set_aliases(self.data, st.aliases)
            for ref_name, cfg in sorted(st.ref_config.items()):
                versions.set_ref_config(self.data, ref_name, cfg)
        if self.plan.seq_next is not None:
            items.heads.claim(self.data, SEQ_KERNEL)
            with items.heads.update(self.data, SEQ_KERNEL, SEQ_HEAD) as doc:
                doc["next"] = self.plan.seq_next

    def working(self):
        """Freeze the stopped working files without changing incomplete historical evidence."""
        for name, state in sorted(self.plan.kernels.items()):
            artifact = os.path.join(self.data, name + '.json')
            if not is_plain_file(artifact):
                continue
            cubin = os.path.join(self.work, name, name + '.cubin')
            versions.snapshot_version(self.data, read_json(artifact), artifact_file=name + '.json',
                cubin_path=cubin if is_plain_file(cubin) else None,
                index_entry=self.relocated(state.picker), origin={'kind': 'carry-over'})
            self.report.new['working_snapshot'] += 1

    def run(self):
        items.ensure_layout(self.data)
        # Retain only the native connection; each item operation keeps its own
        # family scope and transaction policy while this offline phase streams files.
        with items.database.connection(self.data):
            items.stamp_restored_work(self.work)
            for root, rel, _source in self.plan.directories:
                _plain_dir(self.target(root, rel))
            self.files(self.plan.workspace)
            self.generated(self.plan.generated)
            self.kernels()
            self.items()
            self.aliases()
            self.working()
            from ..items.copy_keys import seed_copies
            seed_copies(self.data, self.work)
            items.flush(self.data)
