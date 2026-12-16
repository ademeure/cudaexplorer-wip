"""The dedicated process that holds KernelBox's cuda-queue lease (``KBOX_GPU_BROKER``, driven by
``gpu_broker.BrokerLease``). The broker's watchdog SIGKILLs the process holding a lease that
expires, so this process holds it and the KernelBox server does not.

    gpu_broker_controller.py SOCKET GPUS      GPUS: "*" for the whole node, or the broker's GPU names

It runs with the cuda-queue checkout (``KBOX_GPU_BROKER_SDK``) alone on PYTHONPATH, imports nothing
of KernelBox, and answers each line of stdin with one line:

    acquire    granted MS     once the broker grants KernelBox the GPU; the lease runs MS ms more
    check      keep | yield   whether a peer waits and this turn has lasted long enough
    handover   granted MS     once it has given the GPU to that peer and got it back
    refresh    ok MS          the broker restarted the turn's deadline after real progress
    release    released       the turn ends

It prints ``ready`` once the broker knows it, ``error TEXT`` and exits on any failure, and gives
back a held turn when its input ends.
"""
import sys


def serve_lease(lease, control) -> None:
    def remaining() -> int:
        return int(control("LEASE_TIME " + lease.lease_id, lease.path))

    def granted() -> str:
        lease.acquire()
        return f"granted {remaining()}"

    def check() -> str:
        return "yield" if lease.wanted() else "keep"

    def handover() -> str:
        lease.release("checkpoint")
        return granted()

    def refresh() -> str:
        lease.refresh()
        return f"ok {remaining()}"

    def release() -> str:
        lease.release()
        return "released"

    steps = {"acquire": granted, "check": check, "handover": handover, "refresh": refresh,
             "release": release}
    for line in sys.stdin:
        print(steps[line.strip()](), flush=True)


def main(socket_path: str, gpus: str) -> None:
    try:
        # Imported here, not at the top: only this process has the cuda-queue checkout on its path,
        # and anything that imports every kernelbox.mcp module (a tree scan) must not need it.
        from gpuqueue.client import Lease, control
        # Nothing to drain at release: KernelBox gives the turn back between items, or once its
        # dispatch and any worker it killed have ended.
        lease = Lease("kernelbox", drain=lambda: None, path=socket_path, gpus=gpus)
    except Exception as exc:
        print("error", str(exc).replace("\n", " ") or type(exc).__name__, flush=True)
        raise SystemExit(1) from None
    print("ready", flush=True)
    try:
        serve_lease(lease, control)
    except Exception as exc:
        print("error", str(exc).replace("\n", " ") or type(exc).__name__, flush=True)
        raise SystemExit(1) from None
    finally:
        try:
            lease.close()
        except Exception:
            pass    # exiting closes the connection, and the broker frees the grant


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
