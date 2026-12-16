"""Warm workflow helpers live only for the operation that uses them."""
from __future__ import annotations

import contextlib
import multiprocessing
import os
import sys
import threading
import time
from rsi_core.fdpull import recv_handle, send_handle

from kerneltools import workflow_pool
from rsi_core import serve_mode

from . import zygote


def start(srv, warm, count, *, until, cancelled, on_wait):
    """Warm helpers forked from ``warm`` for one operation, or None to run its batches in plain
    processes. Only an operation that uses helpers waits for a parent that is still warming, as
    the first ktime after a restart does, and calls ``on_wait()`` when it starts to; no other
    operation waits for the parent. Both the wait and the forks stop at ``until`` or once
    ``cancelled()``, and the forks also stop once ``cancelled()`` raises: a fork that would start
    later never starts, and the helpers that did are retired, as when too few start. A
    fork already under way finishes on the zygote's own clock.

    The key every helper must compute is this process's own, as for every serve, but for one whose
    parent installed the tool sandbox while this process did not (_parent_sandboxes_alone). That
    parent turned NVDISASM_WARM off (toolbox.enable_local), so its helpers refused this process's
    key, and theirs comes from the parent itself (_helpers_key). When a key fork that will not stop
    is all there is, the answer is a bundle with no helper channel, which job() gives the lane as
    none and the operation retires as it retires helpers."""
    if not workflow_pool.enabled() or count == 0 or warm is None:
        return None  # The existing CPU batch-process path handles an unavailable shared speedup.
    if not warm.wait_ready(0.0):
        if warm.state == 'failed':
            return None
        on_wait()
        if not warm.wait_ready(max(0.0, until - time.monotonic()), cancelled):
            return None
    count = min(count, workflow_pool.capacity())
    if count <= 0:
        return None
    config = _config(srv)
    bundle = _bundle([])
    key = _helpers_key(srv, warm, config, bundle, until, cancelled)
    if key is None:
        # no key the helpers would compute, so no helper: plain processes, as above
        return bundle if bundle['children'] else None
    children = bundle['children']
    from ..items import family
    loan = family.lend(request=True)

    stopped = False

    def factory(stream, key, idle, log):
        nonlocal stopped
        if not stopped:
            stopped = _should_stop(until, cancelled)
        if stopped:
            return None  # spawn_fd_workers skips this slot and every later one: too few start
        mine, theirs = multiprocessing.get_context('spawn').Pipe()
        try:
            handles = tuple(zygote.FdSlot(3 + i) for i in range(len(loan.descriptors())))
            child = warm.fork(_main, (zygote.FdSlot(0), zygote.FdSlot(1), zygote.FdSlot(2),
                                     loan.inventory(), handles), {},
                              (theirs.fileno(), stream, log, *loan.descriptors()))
            if child is None:
                return None  # Zygote.fork's "spawn it yourself": spawn_fd_workers skips the slot
            children.append(child)
            child.peak_rss_bytes = warm.peak_rss_bytes
            mine.send({**config, 'key': key, 'idle': idle})
            return child.pid, os.dup(child._pidfd)
        finally:
            mine.close()
            theirs.close()

    try:
        with serve_mode.local_memo_scope(None), serve_mode.batch_memo():
            bundle['value'] = workflow_pool.spawn_fd_workers(count, root=srv.workdir, key=key,
                                                             factory=factory)
        if bundle['value'] and len(children) == count:
            return bundle
        retire(bundle)  # too few started, as with no pool key: plain processes, as above
        return None
    except BaseException:
        retire(bundle)
        raise
    finally:
        loan.close()


def _config(srv):
    """What a helper of ``srv`` is told once it is forked, but for its key and idle time."""
    return {'workdir': srv.workdir, 'data_dir': srv.data_dir, 'private': srv.personal_client(),
            'reads': srv.person.read_roots if srv.person else ()}


def _bundle(children):
    """The forked ``children`` and their channels' value, which retire() stops and closes, and the
    memo entry of the key the helpers were given (``key_memo``: the serve, the entry), or None when
    the serve gave them its own key."""
    return {'value': None, 'children': children, 'closed': False, 'lock': threading.Lock(),
            'key_memo': None}


def _should_stop(until, cancelled):
    """Whether a helper start stops now: at ``until``, once ``cancelled()``, or once that raises."""
    try:
        return cancelled() or time.monotonic() >= until
    except Exception:  # noqa: BLE001 - a cancel check that fails starts no more helpers
        return True


# How long a key fork that answered gets to leave by itself before it is stopped: all it has left to
# run is its session's cleanup and its exit handlers.
_KEY_FORK_EXIT_S = 1.0


def _parent_sandboxes_alone():
    """Whether this serve's warm parent installed the tool sandbox (op_worker._enable_tool_sandbox)
    while this process did not, which a plain sandboxed serve and a people front's root serve do.
    Everywhere else the two run the same tools in the same environment: a serve with the sandbox
    off, whose parent never installs it, and a person's backend, which installed it itself
    (personal_backend.py) before it forked its parent."""
    from .. import toolbox
    from .op_worker import workers_sandboxed
    return not toolbox.sandboxed() and workers_sandboxed()


def _helpers_key(srv, warm, config, bundle, until, cancelled):
    """The identity key this operation's helpers will compute at their start, or None, and then no
    helper starts. It is the serve's own key, as on every serve before, unless the parent sandboxes
    alone (_parent_sandboxes_alone). Then it comes from ``warm`` through a one-shot fork
    (_fork_key), and the serve keeps the last one it got (``srv._helpers_key_memo``, the parent's
    pid, the serve's own key and the helpers' key) for as long as the parent and the serve's own
    key are the ones it was got with. The parent's environment is fixed for its life, and the
    serve's own key moves when the tools' files or the serve's environment do. A memo that is stale
    all the same costs only plain processes, because each helper still checks the key, and
    retire() drops the memo in ``bundle['key_memo']`` once its helpers leave early. A serve that
    cannot name its own tools starts no helper, as before."""
    with serve_mode.local_memo_scope(None), serve_mode.batch_memo():
        own = workflow_pool.identity_key()
    if own is None or not _parent_sandboxes_alone():
        return own
    memo = getattr(srv, '_helpers_key_memo', None)
    if memo is None or memo[:2] != (warm.pid, own):
        key = _fork_key(warm, config, bundle, until, cancelled)
        if key is None:
            return None
        memo = srv._helpers_key_memo = (warm.pid, own, key)
    bundle['key_memo'] = (srv, memo)
    return memo[2]


def _fork_key(warm, config, bundle, until, cancelled):
    """The identity key from a one-shot fork of ``warm`` that sets itself up as a helper does and then
    computes it (_key_main), or None: ``until`` or a cancel came before the fork or before its
    answer, the parent refused the fork (Zygote.fork's None), or the fork failed, computed no key or
    would not stop. A fork that answered gets a moment to leave by itself; then it is stopped, and
    one that will not stop stays in ``bundle``, whose retire the operation tries again."""
    if _should_stop(until, cancelled):
        return None                             # a late or cancelled operation starts no process
    mine, theirs = multiprocessing.get_context('spawn').Pipe()
    child, answered, key, left = None, False, None, []
    try:
        child = warm.fork(_key_main, (zygote.FdSlot(0),), {}, (theirs.fileno(),))
        theirs.close()                          # the fork holds the only other end now: its exit is EOF
        if child is not None:
            child.peak_rss_bytes = warm.peak_rss_bytes  # counted as a helper is while it lives
            mine.send(config)
            answered, key = _key_answer(mine, until, cancelled)
    except (OSError, EOFError, ValueError):
        pass                                    # its pipe broke or its answer was not JSON: no helper
    finally:
        mine.close()
        theirs.close()
        if child is not None:
            if answered:
                child.join(_KEY_FORK_EXIT_S)
            left = _stop([child])
            bundle['children'] += left
    return None if child is None or left else key


def _key_answer(conn, until, cancelled):
    """(whether the key fork on ``conn`` answered, the key it answered or None), waiting for its
    answer until ``until`` or a cancel. It answers in JSON, the one form the serve reads from a
    process it started (zygote.wire_recv)."""
    while not conn.poll(0.05):
        if _should_stop(until, cancelled):
            return False, None
    answer = zygote.wire_recv(conn, timeout=max(0.0, until - time.monotonic()))
    return True, answer if isinstance(answer, str) else None


def _forget_key(key_memo):
    """Drop the serve's memo of its helpers' key while it still holds ``key_memo``'s entry."""
    if key_memo is not None:
        srv, entry = key_memo
        if getattr(srv, '_helpers_key_memo', None) is entry:
            srv._helpers_key_memo = None


def job(bundle):
    if bundle is None or not bundle['value']:
        return None, ()
    descriptors = workflow_pool.fd_worker_fds(bundle['value'])
    return (bundle['value'], len(descriptors)), descriptors


def send(connection, pid, descriptors):
    for fd in descriptors:
        send_handle(connection, fd, pid)


@contextlib.contextmanager
def receive(connection, information):
    """Use this job's helper channels; no family descriptors travel per batch."""
    if information is None:
        yield
        return
    value, count = information
    descriptors = []
    previous = os.environ.pop('KBOX_WORKFLOW_FDS', None)
    mapped = None
    try:
        for _ in range(count):
            descriptors.append(recv_handle(connection))
        mapped = workflow_pool.remap_fd_workers(value, descriptors)
        os.environ['KBOX_WORKFLOW_FDS'] = mapped
        yield
    finally:
        if mapped is not None:
            workflow_pool.close_fd_workers(mapped, retire=False)
        else:
            for fd in descriptors:
                os.close(fd)
        if previous is None:
            os.environ.pop('KBOX_WORKFLOW_FDS', None)
        else:
            os.environ['KBOX_WORKFLOW_FDS'] = previous


def retire(bundle):
    if bundle is None:
        return []
    with bundle['lock']:
        if bundle['closed']:
            return []
        if bundle['value'] is not None:
            # Until this close the serve holds every helper's channel, so a helper that has left by
            # now refused its key (at its start, or at a hello once its tools changed) or failed:
            # either way a serve that asks the parent for the key (_helpers_key) asks it again.
            if any(not child.is_alive() for child in bundle['children']):
                _forget_key(bundle.get('key_memo'))
            workflow_pool.close_fd_workers(bundle['value'], retire=False)
            bundle['value'] = None
        bundle['children'] = _stop(bundle['children'])
        if bundle['children']:
            raise RuntimeError('an operation workflow helper did not stop; cleanup remains pending')
        bundle['closed'] = True
    return []


def _stop(children):
    """Stop each of ``children`` (helpers, or a key fork) and close each one that stopped -> those
    that did not, whose exact handles the caller keeps for a later try."""
    remaining = []
    for child in children:
        if child.is_alive():
            child.terminate()
    for child in children:
        child.join(2)
        if child.is_alive():
            from .worker_pool import _kill_process_tree
            _killed, problems = _kill_process_tree(child)
            if problems:
                remaining.append(child)
                continue
        if child.is_alive():
            remaining.append(child)
        else:
            child.close()
    return remaining


def _become_helper(config):
    """What a fresh fork of the warm parent does before it computes a helper's identity key: it takes
    a session of its own and binds its terminating signal (zygote.personal_shutdown), and on a
    person's serve it drops KernelBox's names and confines its reads to that person's. A helper
    (_main) and the fork that computes the key its helpers must share (_key_main) both run it, so
    both keys are computed in the same environment, with the same files readable."""
    if os.getsid(0) != os.getpid():
        os.setsid()
    zygote.personal_shutdown()
    if config['private']:
        from rsi_core import fdpull
        from .personal_backend import confine_reads, without_kernelbox
        fdpull.keep_taker()                      # before the layer below, as op_worker does
        without_kernelbox()
        confine_reads(config['reads'], os.path.dirname(config['data_dir']))


def _key_main(conn):
    """The one-shot fork behind _helpers_key: it sets itself up as a helper does, then answers the
    identity key a helper computes at its start (workflow_pool.serve_fd) and leaves."""
    from . import worker_pool
    config = conn.recv()
    _become_helper(config)
    try:
        zygote.wire_send(conn, workflow_pool.identity_key())
    finally:
        worker_pool.finish_personal_session()


def _main(conn, stream, log, inventory, handles):
    from . import worker_pool
    from .. import toolbox
    config = conn.recv()
    conn.close()
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    log.close()
    _become_helper(config)

    def run(plan):
        from kerneltools import sass_workflow
        memo = plan.get('local_memo') or {}
        directory = memo.get('directory')
        if (not isinstance(directory, str) or os.path.basename(directory) != '.products'
                or os.path.dirname(os.path.dirname(directory)) != os.path.realpath(config['workdir'])
                or os.path.realpath(directory) != directory):
            raise ValueError('the workflow plan has no confined kernel owner')
        kernel = os.path.dirname(directory)
        with serve_mode.local_memo_scope(directory, memo['max_bytes']), serve_mode.batch_memo():
            # the lane worker's roots for an op on this kernel (op_worker._op_tool_scope): the
            # kernel's own dir and temp dir, and never the serve's data folder, which no tool of a
            # plan reads, since a plan's files are all under the kernel's dir
            with toolbox.op_scope(read_dirs=(kernel,), write_dirs=(kernel,), own_tmp=kernel):
                return sass_workflow.run_batch_plan(plan)

    fd = os.dup(stream.fileno())
    stream.close()
    from ..items import family
    loan = family.receive_fds(inventory, [handle.fileno() for handle in handles])
    with loan.adopted():
        try:
            workflow_pool.serve_fd(fd, config['key'], config['idle'], sys.maxsize, float('inf'), run_plan=run)
        finally:
            worker_pool.finish_personal_session()
