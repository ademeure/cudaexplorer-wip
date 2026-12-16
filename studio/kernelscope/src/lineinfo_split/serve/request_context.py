"""Request facts and per-request execution state shared by transport adapters."""
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

from .principal import _is_browser, agent_tagged as _agent_tagged, placement_person as _placement_person


@dataclass
class DispatchRequest:
    actor: str = "unknown"
    from_loopback: bool = False
    gpu_priority: Optional[str] = None
    person_slots: bool = False             # a signed person (principal.takes_person_slots)
    signed_person: bool = False            # a signed person, whether or not this serve keeps slots for people
    slot_wait_s: Optional[float] = None    # set when the op took its slot: its whole queue (dispatch)
    via_mcp: bool = False
    accept_ms: int = 0
    received_at: Optional[float] = None
    first_byte_at: Optional[float] = None
    prefetch: bool = False
    queued_run: bool = False
    lane_seq: Optional[int] = None
    lane_tickets: Any = None             # pending submission's places in its lanes' queues
    admission: Optional[dict] = None
    client_gone: Optional[Callable[[], bool]] = None
    ktime_pre: Any = None
    client_addr: Optional[str] = None      # the TCP peer: the fair-turn key of a caller who is nobody
    browser: bool = False                  # a browser sent it: the page's own work (serve/activity.py)
    # its GPU jobs wait the most a call may ask for a placement unless it names placement_wait_s
    # (principal.placement_person)
    placement_person: bool = False
    # a stamped GPU op's page caller (serve/own_gpu.py:PageJob): it runs on the person's own GPU
    gpu_job: Any = None
    # the kernels it names and whether each existed before it ran, which its op marks under its
    # family hold (serve/kernel_marks.py:before); None for a request that only reads
    marks: Any = None
    # what it writes, read where it writes it (serve/kernel_marks.py:watching), marked once more
    # under its family hold
    writes: Any = None
    # the KernelBox runs a serve that restarted for a release handed this run (run_jobs.hand_over):
    # its op collects them by their ids instead of sending them again (run_pending.resume)
    resume: Any = None
    # a handed-over run whose submit was done: its follow job's FOLLOW_KEY (serve/run_follow.py)
    follow: Any = None
    # the kernel the request's people.ADMITTED_BUILD_HEADER names, which only a personal front sets: the build it
    # let this request through as (recompile_phased.proof_refusal)
    admitted_build: Optional[str] = None
    # how the reply names to that front the kernel whose build its 409 build_unadmitted asks to be let through as
    # first, as handler.end_headers sends it (people.UNADMITTED_BUILD_HEADER); None for a request the serve made
    unadmitted: Optional[Callable[[str], None]] = None
    # how the reply names to that front the kernel whose build it leaves parked: it takes that build's token, and
    # handler.end_headers sends the kernel this serve's record booked with it while the record still holds the build
    # (people.PARKED_BUILD_HEADER, worker_pool.parked_kernel), so the collect of that build's proof takes over its
    # room; None as above
    parked: Optional[Callable[[str], None]] = None
    # the id the personal front gave this GPU operation for the owner's activity log (activity_log.ID_HEADER),
    # under which its dispatch leaves the op's facts for the front to take; None for any other request
    activity_id: Optional[str] = None

    @property
    def person_op(self) -> bool:
        """Whether a person ran this op themselves, by which the reap orders the warm workers it retires
        (lanes.py:_free_lane, worker_pool._person_used): it is on the person's GPU line (``gpu_priority`` None,
        so no agent, MCP call, request the page sent for its pairing agent or caller who is nobody), it comes
        from their page (a browser) or under their signature (``signed_person``), and it is no SASS editor
        prefetch, which runs ahead of need. A request the serve makes itself (internal_dispatch, a person's
        starting install) is neither from a page nor signed, and neither is a loopback script, which an agent's
        looks like."""
        return self.gpu_priority is None and (self.browser or self.signed_person) and not self.prefetch

    def fork_pending(self, *, lane_seq):
        return replace(self, admission=None, queued_run=True,
                       lane_seq=lane_seq, lane_tickets=None, ktime_pre=None, client_gone=None,
                       marks=None, writes=None)

    @classmethod
    def from_handler(cls, handler):
        headers = getattr(handler, "headers", None) or {}
        actor = getattr(handler, "_actor", "unknown")
        browser = _is_browser(headers)
        return cls(
            actor=actor,
            from_loopback=getattr(handler, "_from_loopback", False),
            gpu_priority=getattr(handler, "_gpu_priority", None),
            person_slots=getattr(handler, "_person_slots", False),
            signed_person=getattr(handler, "_signed_person", False),
            client_addr=(getattr(handler, "client_address", None) or (None,))[0],
            browser=browser,
            via_mcp=getattr(handler, "_via_mcp", False),
            placement_person=_placement_person(
                actor, signed_person=getattr(handler, "_signed_person", False), browser=browser,
                from_loopback=getattr(handler, "_from_loopback", False),
                agent_token=str(headers.get("Authorization") or "").startswith("Bearer "),
                via_mcp=getattr(handler, "_via_mcp", False), agent_tag=_agent_tagged(headers)),
            accept_ms=handler._accept_ms(),
            received_at=getattr(handler, "_t_recv", None),
            first_byte_at=getattr(handler, "_t_first_byte", None),
            prefetch=getattr(handler, "_prefetch", False),
            client_gone=getattr(handler, "_client_gone", None),
            admitted_build=_admitted_build(headers),
            activity_id=_activity_id(headers),
            unadmitted=lambda name: setattr(handler, "build_unadmitted", name),
            parked=lambda token: setattr(handler, "build_parked", token))


def _activity_id(headers) -> Optional[str]:
    """The id in the request's one activity_log.ID_HEADER, which the personal front sets and passes on from no client
    (people._FRONT_HEADERS), else None. A serve with no front keeps the facts of such a request for nobody, at most
    activity_log.FACTS_MAX of them."""
    from .activity_log import ID_HEADER
    named = headers.get_all(ID_HEADER) if hasattr(headers, "get_all") else None
    return named[0] if named and len(named) == 1 else None


def _admitted_build(headers) -> Optional[str]:
    """The kernel the request's one people.ADMITTED_BUILD_HEADER names, else None. The personal front sets it and
    passes on no client's copy (people._FRONT_HEADERS), and a person's serve takes only its front's requests (its
    boot key, handler._personal_or_proxy); on a serve with no front nothing reads it (recompile_phased.proof_refusal
    reads it only on a person's serve, ``cfg.private_workspace``)."""
    from .people import ADMITTED_BUILD_HEADER
    named = headers.get_all(ADMITTED_BUILD_HEADER) if hasattr(headers, "get_all") else None
    return named[0] if named and len(named) == 1 else None
