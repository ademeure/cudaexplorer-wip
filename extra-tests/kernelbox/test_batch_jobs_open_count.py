"""``BatchJobStore.open_count``: the unfinished async submissions of every agent, which
``server_status.batch_jobs.open`` shows so a deploy can see that replacing the router would lose them."""
import asyncio

from kernelbox.mcp.batch_jobs import BatchJobStore


def _job(store, agent):
    return store.create(agent, n_items=1, gpu_type=None, loop=asyncio.new_event_loop())


def test_open_count_counts_the_unfinished_jobs_of_every_agent():
    store = BatchJobStore()
    assert store.open_count() == 0
    a, b = _job(store, "agent-a"), _job(store, "agent-b")
    assert store.open_count() == 2
    a.finish({"ok": True})
    assert store.open_count() == 1
    b.fail("boom")
    assert store.open_count() == 0
