"""Out-of-order result spooling, sharded JSON output and the memory gate for the corpus index."""
from __future__ import annotations

import io
import json
import os
import pickle
import sys
import time
from concurrent.futures import FIRST_COMPLETED, wait

from rowcache_io import mem_available_gb
from rsi_core import plain_pickle
from rsi_core.io import atomic_open


def _spool_result(function, item, index: int, directory: str,
                  max_result_bytes: int):
    """Run one item and spool its possibly huge result to disk; futures carry only (path, size)."""

    result = function(item)
    path = os.path.join(directory, f'{index:012d}.pickle')

    class LimitedWriter:
        def __init__(self, stream, limit):
            self.stream = stream
            self.limit = limit
            self.written = 0

        def write(self, data):
            size = len(data)
            if self.written + size > self.limit:
                raise ValueError(
                    f'corpus-index result {index} exceeds spool item limit '
                    f'({self.limit} bytes)')
            written = self.stream.write(data)
            self.written += written
            return written

    # A spool file lives for one run, so it is not flushed to disk.
    with atomic_open(path, fsync=False) as raw:
        pickle.dump(result, LimitedWriter(raw, max_result_bytes), protocol=pickle.HIGHEST_PROTOCOL)
    return path, os.path.getsize(path)


def _read_spooled_result(path: str):
    with open(path, 'rb') as fh:
        data = fh.read()
    reader = plain_pickle.Unpickler(io.BytesIO(data), plain_pickle.class_table())
    result = reader.load()
    if reader.consumed() != len(data):
        raise ValueError(f'trailing data in corpus-index spool result: {path}')
    return result


def ordered_spooled_map(executor, function, items, max_pending: int, *,
                        spool_dir: str, max_spool_files: int,
                        max_spool_bytes: int):
    """Run continuously but yield in input order. Harvesting FIRST_COMPLETED means a slow cubin
    never drains the queue; submission pauses only at the file/byte high-water marks (the byte
    mark is soft by the results already running)."""

    if max_pending < 1:
        raise ValueError('max_pending must be positive')
    if max_spool_files < max_pending:
        raise ValueError('max_spool_files must be at least max_pending')
    if max_spool_bytes < 1:
        raise ValueError('max_spool_bytes must be positive')

    indexed_items = iter(enumerate(items))
    in_flight = {}
    ready = {}
    next_yield = 0
    buffered_bytes = 0
    exhausted = False
    failure_seen = False

    def refill():
        nonlocal exhausted
        if failure_seen:
            return
        while (
            not exhausted
            and len(in_flight) < max_pending
            and len(in_flight) + len(ready) < max_spool_files
            and buffered_bytes < max_spool_bytes
        ):
            try:
                index, item = next(indexed_items)
            except StopIteration:
                exhausted = True
                break
            future = executor.submit(
                _spool_result,
                function,
                item,
                index,
                spool_dir,
                max_spool_bytes,
            )
            in_flight[future] = index

    refill()
    try:
        while in_flight or ready:
            if next_yield in ready:
                kind, value = ready.pop(next_yield)
                next_yield += 1
                if kind == 'error':
                    raise value
                path, size = value
                try:
                    result = _read_spooled_result(path)
                finally:
                    try:
                        os.unlink(path)
                    finally:
                        buffered_bytes -= size
                refill()
                yield result
                continue

            if not in_flight:
                raise RuntimeError(
                    f'missing corpus-index spool result at input position {next_yield}')
            completed, _pending = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
            for future in completed:
                index = in_flight.pop(future)
                try:
                    path, size = future.result()
                except BaseException as exc:
                    ready[index] = ('error', exc)
                    failure_seen = True
                else:
                    ready[index] = ('result', (path, size))
                    buffered_bytes += size
            refill()
    finally:
        # Running workers cannot be cancelled; wait so their spool files are reclaimed here.
        for future in in_flight:
            future.cancel()
        if in_flight:
            settled, _pending = wait(tuple(in_flight))
            for future in settled:
                try:
                    path, _size = future.result()
                except BaseException:
                    continue
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
        for kind, value in ready.values():
            if kind == 'result':
                path, _size = value
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass


class ShardedJsonObjects:
    def __init__(self, directory: str, shards: int):
        self.directory = directory
        self.streams = [None] * shards
        self.entries = 0

    def add(self, shard: int, key: int | str, value: object) -> None:
        stream = self.streams[shard]
        if stream is None:
            stream = open(
                os.path.join(self.directory, f'{shard:02d}.json'), 'w',
                encoding='utf-8', buffering=1 << 20,
            )
            self.streams[shard] = stream
            stream.write('{')
        else:
            stream.write(', ')
        json.dump(str(key), stream)
        stream.write(': ')
        json.dump(value, stream)
        self.entries += 1

    def close(self) -> int:
        for stream in self.streams:
            if stream is not None:
                stream.write('}')
                stream.close()
        return self.entries


def wait_for_memory(floor_gb: float):
    waited = 0.0
    while mem_available_gb() < floor_gb:
        if waited == 0.0:
            print(f'  [mem] MemAvailable {mem_available_gb():.1f} GiB '
                  f'< floor {floor_gb} GiB — parking extraction…', file=sys.stderr)
        time.sleep(5)
        waited += 5
        if waited > 3600:
            print('  [mem] still parked after 1h — proceeding cautiously',
                  file=sys.stderr)
            break
    if waited:
        print(f'  [mem] resumed after {waited:.0f}s (MemAvailable '
              f'{mem_available_gb():.1f} GiB)', file=sys.stderr)
    return waited
