"""How KernelScope's long jobs run the garbage collector: the serve, each op worker, the zygote and
every other console command tune it once (tune_gc), so the processes that build, plan and capture
collect alike."""
import gc

# CPython's default (700, 10, 10). A build of the llama1b megakernel allocates millions of
# long-lived rows and records, so at the default each build ran a dozen full collections that
# walked the whole heap and freed almost nothing: 6.4 s of a 24 s warm edit. Collecting the
# young generation every 100k allocations, and the oldest at most every 100 middle ones, cut a
# warm edit to about 17 s. A large ktime plan run from the command line (topk_csa)
# collected for 4 to 6 s of its 43 to 46 s of CPU at the default and about 1 s with these, at
# the same peak memory. Reference counting still frees everything without a cycle at once.
GC_THRESHOLDS = (100_000, 50, 100)


def tune_gc() -> None:
    """Freeze what the process has loaded, so no collection walks it again, and collect less
    often (GC_THRESHOLDS). The serve, each op worker and the zygote call it once, after
    load_server; any other console command calls it once, before its verb (cli.main)."""
    gc.freeze()
    gc.set_threshold(*GC_THRESHOLDS)
