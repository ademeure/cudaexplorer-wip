"""The torch-free Modal MCP router: one process owns request, rate and batch
state; tokens come only from the kbox-mcp-tokens Secret, and none refuses startup.
A page-only router (KBOX_PAGE_ONLY=1) serves only the page link (page_link.py): no
/mcp, so no tokens and no Secret."""
from __future__ import annotations

import functools
import os
import time

#: server_status ``boot.image_ready``: the image is in and Python is up.
_IMAGE_READY_AT = time.time()
from concurrent.futures import ThreadPoolExecutor

import modal

from kernelbox import gpu_app_state, _modal_prebuilt
from kernelbox.volume_gate import GATE
from kernelbox.modal_shared import (  # noqa: F401  (ROUTER_LABEL and the router lookups: this module's names before)
    APP_NAME,
    GPU_REGION,
    MCP_REGION,
    ROUTER_LABEL,
    TASK_STORE_MOUNT as _TASK_STORE_MOUNT,
    TASK_STORE_VOLUME as _TASK_STORE_VOLUME,
    app,
    live_router_url,
    router_address_refusal,
    router_label,
)
from kernelbox.mcp import settings as _settings
# modal_image registers no function: cubin_cache_sweep shares the image.
from kernelbox.mcp.modal_image import (  # noqa: F401
    MCP_BASE_REGISTRY,
    _COMPILEIQ_ENABLED,
    _DEPLOY_MCP_IMAGE_ENV,
    _MCP_CONSTRAINTS,
    _MCP_PACKAGES,
    _MCP_PIN,
    _REMOTE_MCP_CONSTRAINTS,
    _mcp_base_image,
    _mcp_image_env,
    mcp_image,
)


# Lazy: no control-plane RPC at import.
def _dict_factory(name: str):
    @functools.cache
    def get():
        return modal.Dict.from_name(name, create_if_missing=True)
    return get


_get_tracker_dict = _dict_factory("kbox-mcp-tracker")
_get_rate_limiter_dict = _dict_factory("kbox-mcp-rate-limiter")
# The page link's pending codes (mcp/page_link.py), and the spend cap's USD per UTC date
# (mcp/spend.py).
_get_page_link_dict = _dict_factory("kbox-page-link")
_get_usd_spend_dict = _dict_factory("kbox-gpu-spend")

# The page link's keys: a Volume of their own, which only this router mounts (never a GPU class,
# which mounts the task store), where they outlast a Dict entry's 7 idle days.
_PAGE_KEYS_VOLUME = modal.Volume.from_name("kbox-page-keys", create_if_missing=True)
_PAGE_KEYS_MOUNT = "/var/kbox-page-keys"

# The cost log (mcp/usage_log.py, docs/USAGE_LOG.md): a Volume only this router mounts and only its
# log thread writes, so no reload ever takes the mount away from a write.
_USAGE_VOLUME = modal.Volume.from_name("kbox-usage", create_if_missing=True)
_USAGE_MOUNT = "/var/kbox-usage"

#: What the router asks Modal for, which is also what Modal bills it at least.
_ROUTER_CPU = 2 if _COMPILEIQ_ENABLED else 0.125
_ROUTER_MEMORY_MIB = 4096 if _COMPILEIQ_ENABLED else 2048


def proc_start_unix(pid: str = "1", *, root: str = "/", ticks=None):
    """btime plus the process's start ticks (stat field 22); None without /proc."""
    try:
        hz = ticks or os.sysconf("SC_CLK_TCK")
        with open(os.path.join(root, "proc", "stat")) as f:
            btime = next(float(ln.split()[1]) for ln in f if ln.startswith("btime "))
        with open(os.path.join(root, "proc", str(pid), "stat"), "rb") as f:
            data = f.read()
        # the command (field 2) may hold spaces and parentheses
        fields = data[data.rfind(b")") + 2:].split()
        return round(btime + int(fields[19]) / float(hz), 3)
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _volume_hooks():
    """Volume calls off the ASGI loop; a blob publish must see its failure. A reload takes the
    mount away while it runs, and so may a commit, so both go through the task-store gate
    (volume_gate.py), which keeps every other request's file I/O on the mount out of them and
    lets the callers waiting at once share one run."""
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kbox-volume-commit")

    def call(method):
        return executor.submit(method).result()

    commit = functools.partial(GATE.commit, functools.partial(call, _TASK_STORE_VOLUME.commit))
    reload = functools.partial(GATE.reload, functools.partial(call, _TASK_STORE_VOLUME.reload))

    def best_effort_commit():
        try:
            commit()
        except Exception as exc:
            import sys
            print(f"[mcp] task store commit failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)

    return commit, best_effort_commit, reload


def _page_volume_hooks():
    """(commit, reload) of the keys' Volume, on a thread of their own: a revoke never waits
    behind an artifact's commit."""
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kbox-page-keys")

    def call(method):
        return executor.submit(method).result()
    return (functools.partial(call, _PAGE_KEYS_VOLUME.commit),
            functools.partial(call, _PAGE_KEYS_VOLUME.reload))


def _start_first_request_lookups(boot: dict, gpu_type: str, page_keys=None, *, include_sass=True) -> None:
    """Make the lookups a cold router's first request waits for, on threads of their own while the
    app build opens its stores: the page keys' reload (page_link.KeyDir.fresh, which a page's first
    signed call makes), the GPU app's ready record (gpu_app_state.check, which caches only a go)
    and, once that says go, the default type's TrustedGpu handle with its run_batch method,
    hydrated and memoized as the dispatch makes them (_gpu_client._posture_cls); and on a second
    thread the SASS tools' capability probe that server_status makes. A personal router shares
    this probe with its first status after tool registration. Only a router that scales to zero
    makes these lookups because it starts when a request is already waiting. Modal hands that
    request over as soon as the app is built. These lookups read Modal's records and the image's
    files without fetching user data or starting a GPU container.
    boot.first_lookups_s and boot.sass_probe_s say how long each lookup took, and
    boot.first_lookups_error or boot.sass_probe_error the type of the exception that stopped one
    (the router's log has its text, and the request makes the lookup again)."""
    def gpu_lookups():
        if page_keys is not None:
            page_keys.fresh()
        from kernelbox import _gpu_client
        verdict, _info = gpu_app_state.check()
        if verdict != "go":                 # the dispatch waits for the GPU app, as it always did
            return
        cls = _gpu_client._posture_cls("trusted", gpu_type)
        cls.hydrate()
        cls().run_batch.hydrate()

    # Import on the main thread, alongside the store reads. On a fresh
    # router this would otherwise contend with the FastMCP import.
    from kerneltools import sassedit as sass_api

    def sass_probe():
        sass_api.sass_service().capabilities()

    def timed(name, work):
        t0 = time.monotonic()
        try:
            work()
            boot[f"{name}_s"] = round(time.monotonic() - t0, 3)
        except Exception as exc:  # noqa: BLE001 - the request makes it again
            boot[f"{name}_error"] = type(exc).__name__
            print(f"[mcp] {name} failed: {type(exc).__name__}: {exc}", flush=True)
    import threading
    lookups = [("first_lookups", gpu_lookups)]
    if include_sass:
        lookups.append(("sass_probe", sass_probe))
    for name, work in lookups:
        threading.Thread(target=timed, args=(name, work), name=f"kbox-{name.replace('_', '-')}",
                         daemon=True).start()


def _build_fastmcp_app():
    body_start = time.time()
    build_t0 = time.monotonic()
    timings: dict[str, float] = {}

    from rsi_core import distribution, serve_mode
    why = serve_mode.retired_mode_refusal()     # before anything starts, so a router never keeps
    if why:                                     # what an old KG_EPHEMERAL=1 asked it to drop
        raise SystemExit(f"[mcp] {why}")
    s = _settings.Settings.from_env(defaults=_settings.MODAL_DEFAULTS)
    from kernelbox.mcp import page_link
    why = page_link.check(s) or page_link.check_runtime(s)
    if why:
        raise SystemExit(f"[mcp] {why}")
    if s.storeless:
        # Opt-in for a self-host's local server only: a Modal router keeps its Volumes and Dicts.
        raise SystemExit("[mcp] KBOX_MCP_STORELESS is for a local server (kbox mcp --storeless); "
                         "a Modal router keeps its stores, so unset it")

    t0 = time.monotonic()
    from kernelbox.mcp import auth as mcp_auth
    from kernelbox.mcp import state as mcp_state
    state_import_s = time.monotonic() - t0
    # Before FastMCP, so basicConfig adds no second root handler.
    mcp_state._setup_logging(level=s.log_level, json_format=s.log_json)
    st = mcp_state.ServerState(s)
    # Before container_start the time is Modal's (build, placement); after it, ours.
    st.boot.update(container_start=proc_start_unix("1"), image_ready=_IMAGE_READY_AT,
                   module_ready=_MODULE_READY_AT, body_start=body_start)
    # An id on both lists, which the Secret can add after the deploy's check, takes the single-use
    # lane on every call (_refuse_shared_trust). A count, never the ids, as every caller sees boot;
    # the deploy's smoke fails on it, so that deploy rolls back (ops/mcp/modal_smoke.py:judge_status).
    shared = s.trusted_posture_agents & s.studio_agents
    if shared:
        st.boot["trusted_studio_overlap"] = len(shared)

    def build_app():
        t0 = time.monotonic()
        from kernelbox.mcp import app as mcp_app
        timings["import_kbox_mcp_s"] = round(state_import_s + time.monotonic() - t0, 4)
        t0 = time.monotonic()
        app = mcp_app.create_app(s, st)
        timings["register_tools_s"] = round(time.monotonic() - t0, 4)
        st.boot["imports_done"] = time.time()

        # Modal's TLS proxy supplies its own Host, which DNS-rebinding protection would reject.
        try:
            from mcp.server.transport_security import TransportSecuritySettings
            app.settings.transport_security = TransportSecuritySettings(
                enable_dns_rebinding_protection=False,
            )
        except Exception as exc:
            print(f"[mcp] could not override transport_security: {exc}",
                  flush=True)

        # No request affinity and no long-lived GETs at the proxy.
        app.settings.stateless_http = True
        app.settings.json_response = True
        return app, mcp_app

    scales_to_zero = s.min_containers == 0 and not modal.is_local()
    if not scales_to_zero:
        app, mcp_app = build_app()

    from kernelbox.backends import configure
    modal_gpu_type = s.modal_gpu
    t0 = time.monotonic()
    configure(gpu=s.gpu_backend, modal_gpu_type=modal_gpu_type,
              modal_timeout=s.modal_client_timeout_s)
    timings["configure_backends_s"] = round(time.monotonic() - t0, 4)
    print(f"[mcp] modal GPU backend configured: {modal_gpu_type}", flush=True)

    def page_key_dir():
        page_commit, page_reload = _page_volume_hooks()
        return page_link.KeyDir(_PAGE_KEYS_MOUNT, commit=page_commit, reload=page_reload)

    # A router that scales to zero (a person's own KernelBox, or a hosted studio's router, deployed
    # with KBOX_MCP_MIN_CONTAINERS=0) starts because a request waits for
    # it, so it makes that request's lookups and its spend read beside the stores' own reads. An
    # always-on router (KBOX_MCP_MIN_CONTAINERS unset or 1; production leaves it unset) starts as it
    # always did.
    page_keys = page_key_dir() if scales_to_zero and s.page_origins else None

    read_spend = None
    if s.gpu_usd_per_day is not None:
        from kernelbox.mcp import spend as usd_spend
        # The day's spend goes on from the count an earlier router left.

        def read_spend():
            usd_spend.attach(st, _get_usd_spend_dict(), st.persister)

    def open_stores(tracker_pool=None):
        t0 = time.monotonic()
        st.open(tracker_persistence=_get_tracker_dict(),
                rate_limiter_persistence=_get_rate_limiter_dict(),
                tracker_pool=tracker_pool)
        timings["init_server_s"] = round(time.monotonic() - t0, 4)

    # FastMCP imports and tool registration need only st.settings. Overlap them
    # with the store reads, keeping imports on the main thread. Give the spend
    # read, open_stores and its tracker restore one slot each. All three finish
    # before attaching the stores or accepting any request.
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="kbox-start") as pool:
        spend_read = pool.submit(read_spend) if read_spend and scales_to_zero else None
        if scales_to_zero:
            opening = pool.submit(open_stores, pool)
            warm_status = False
            if s.gpu_backend == "modal" and modal_gpu_type:
                t0 = time.monotonic()
                warm_status = distribution.SOURCE_DISTRIBUTION
                _start_first_request_lookups(st.boot, modal_gpu_type, page_keys, include_sass=not warm_status)
                timings["start_lookups_s"] = round(time.monotonic() - t0, 4)
            app, mcp_app = build_app()
            if warm_status:
                # The SASS service and FastMCP contend for imports. Start the
                # status work now, beside any remaining store or client wait.
                # A status arriving immediately can join the same probe.
                t0 = time.monotonic()
                from kernelbox.mcp.tools import meta
                meta.start_status_warmup(st, boot=st.boot)
                elapsed = time.monotonic() - t0
                timings["start_lookups_s"] = round(timings["start_lookups_s"] + elapsed, 4)
            t0 = time.monotonic()
            opening.result()
            timings["store_wait_s"] = round(time.monotonic() - t0, 4)
        else:
            open_stores()
        if spend_read is not None:          # nothing is served before both reads are done
            t0 = time.monotonic()
            spend_read.result()
            timings["spend_wait_s"] = round(time.monotonic() - t0, 4)
        elif read_spend is not None:
            read_spend()

    from kernelbox.mcp.tools import artifacts as artifact_tools
    from kernelbox.mcp.tools import blobs as blob_tools
    st.allowed_paths = []                   # no local path is readable here

    # The cost log: one line per GPU operation, and the router's own every ten minutes, from the
    # container's start, because Modal bills the router's boot too (mcp/usage_log.py).
    from kernelbox.mcp import usage_log
    usage_log.open_router(
        st, _USAGE_MOUNT, commit=_USAGE_VOLUME.commit, started_at=st.boot.get("container_start"),
        router={"cpu_req": _ROUTER_CPU, "mem_req_gib": _ROUTER_MEMORY_MIB / 1024,
                "nonpreemptible": bool(s.nonpreemptible), "region": MCP_REGION,
                "gpu_region": GPU_REGION})

    task_store_dir = (_TASK_STORE_MOUNT if s.task_store_dir is None
                      else s.task_store_dir).strip()
    if s.page_origins and page_keys is None:
        page_keys = page_key_dir()
    if task_store_dir:
        try:
            t0 = time.monotonic()
            commit, best_effort_commit, reload = _volume_hooks()

            artifact_tools.init_artifact_store(
                st, os.path.join(task_store_dir, "artifacts"),
                post_write_hook=best_effort_commit,
            )
            # The Volume, not the mount point: a GPU container mounts it elsewhere.
            try:
                _vol_id = _TASK_STORE_VOLUME.object_id
            except Exception:  # noqa: BLE001 — unhydrated: fall back to the Volume's name
                _vol_id = None
            blob_tools.init_staging_store(
                st, os.path.join(task_store_dir, "staging"),
                post_write_hook=commit,
                store_key="modal-volume:" + (_vol_id or "kbox-task-store"),
            )

            st.ncu_report_reload_hook = reload
            st.staging_reload_hook = reload
            # Spilled GPU results land on the same volume.
            from kernelbox import _gpu_client as _gc
            _gc._result_ref_reload_hook = reload
            _gc._result_ref_cleanup_hook = functools.partial(
                blob_tools.result_refs_complete, st)
            st.ncu_report_dir = os.path.join(task_store_dir, "ncu_reports")
            # No GPU class that runs posted code mounts the build cache's directory.
            try:
                from kernelbox.harness_ext_cache import store_from_settings
                st.ext_cache_store = store_from_settings(
                    s, task_store_dir, commit=best_effort_commit)
            except Exception as exc:  # noqa: BLE001 — the cache stays off
                print(f"[mcp] run_harness build cache init failed: {exc}", flush=True)
            print(f"[mcp] task store initialized at {task_store_dir} "
                  "(Modal Volume persistence enabled)", flush=True)
            timings["task_store_init_s"] = round(time.monotonic() - t0, 4)
        except Exception as exc:
            print(f"[mcp] task store init failed: {exc}", flush=True)
            timings["task_store_init_s"] = round(time.monotonic() - t0, 4)

    if s.page_only:
        # No MCP at all: the page routes alone, whose tools run in this process.
        asgi = page_link.serve_routes(st, app, None, link_store=_get_page_link_dict(),
                                      keys_store=page_keys, scheme="https")
        timings["total_s"] = round(time.monotonic() - build_t0, 4)
        st.boot.update(app_ready=time.time(), startup=timings)
        print(f"[mcp] page only: serving /page/v1/ for {sorted(s.page_origins)}; startup "
              f"timings {timings}", flush=True)
        return asgi

    t0 = time.monotonic()
    tokens = mcp_auth._load_tokens(None, None, unknown_tier="standard")
    timings["load_tokens_s"] = round(time.monotonic() - t0, 4)

    # A Secret with no usable token: a public deploy without auth.
    if not tokens:
        raise SystemExit(
            "Refusing to start Modal deploy with zero loaded "
            "auth tokens. Set `KBOX_MCP_TOKEN` (single-admin), "
            "`KBOX_MCP_TOKENS` (comma-sep tier1), OR "
            "`KBOX_MCP_TOKENS_JSON` (multi-tier) in the "
            "kbox-mcp-tokens Modal Secret. Rerun uv run deploy.py with the same environment "
            "and options. See docs/modal.md. Without authentication every caller would have "
            "access to every tool.")

    t0 = time.monotonic()
    asgi = app.streamable_http_app()
    if distribution.SOURCE_DISTRIBUTION:
        from kernelbox.mcp.menu_encoding import gzip_tool_menu
        asgi = gzip_tool_menu(asgi)
    timings["make_asgi_s"] = round(time.monotonic() - t0, 4)

    t0 = time.monotonic()
    asgi = mcp_auth.make_auth_app(st, asgi, tokens, allow_query_token=False)
    timings["auth_wrap_s"] = round(time.monotonic() - t0, 4)

    if not s.allow_stream_get:
        asgi = mcp_auth._RejectStreamGetApp(
            asgi, mcp_only=True, who=b"kernelbox MCP on Modal uses stateless JSON-RPC POSTs")

    # Whether the proxy delivers a hang-up is checked live at a deploy.
    asgi = mcp_auth._CancelOnDisconnectApp(asgi)

    asgi = mcp_app._BodyLimitMiddleware(asgi, s.max_request_body_bytes, st.body_bytes)

    if s.page_origins:
        # In front of the bearer auth: a page signs each request with its linked key instead.
        asgi = page_link.serve_routes(st, app, asgi, link_store=_get_page_link_dict(),
                                      keys_store=page_keys, scheme="https")

    timings["total_s"] = round(time.monotonic() - build_t0, 4)
    st.boot.update(app_ready=time.time(), startup=timings)
    print(f"[mcp] startup timings {timings}", flush=True)

    return asgi


def _refuse_unstartable_page_link() -> None:
    """Refuse at deploy the page settings a router would refuse at its start (page_link.check:
    settings only, since the deploy shell need not have the router's packages)."""
    from kernelbox.mcp import page_link
    why = page_link.check(_settings.Settings.from_env(defaults=_settings.MODAL_DEFAULTS))
    if why:
        raise SystemExit(f"[mcp] {why}")


_refuse_unstartable_page_link()


def _refuse_shared_trust() -> None:
    """Refuse at deploy a studio's token on the trusted posture's list
    (settings.trusted_posture_refusal). In a container the kbox-mcp-tokens Secret, which the deploy
    shell cannot see, can still put an id on both lists. The router then starts, and says so,
    because a call never gets the trusted lane for such an id (tools/run.py:trusted_posture_granted)
    and a router that stopped would stop every caller."""
    why = _settings.trusted_posture_refusal(
        _settings.Settings.from_env(defaults=_settings.MODAL_DEFAULTS))
    if why and modal.is_local():
        raise SystemExit(f"[mcp] {why}")
    if why:
        print(f"[mcp] WARNING: {why}. Until it is removed, each such id's calls take the single-use lane, "
              "and server_status.boot.trusted_studio_overlap counts them.", flush=True)


_refuse_shared_trust()

# The deploy (and the container's re-import) refuses a GPU task deadline the
# deployed GPU Function would cut first (settings.py).
_settings.Settings.from_env(
    defaults=_settings.MODAL_DEFAULTS).check_gpu_function_timeout()

# The router's address label (kernelbox.modal_shared.router_label, with the check every deploy of the app makes
# before anything deploys, beside the app's definition): a hosted install's suffixed label, else Modal's own.
#: the label this deploy gives mcp_server (kernelbox.deploy checks the live address against it)
MCP_SERVER_LABEL = router_label()


@app.function(
    image=mcp_image,
    region=MCP_REGION,
    cpu=_ROUTER_CPU,
    # sass_resize's all-pinned audit loads the scheduler of record (~0.9 GB per arch).
    memory=_ROUTER_MEMORY_MIB,
    scaledown_window=_settings.env_value("scaledown_s"),
    timeout=_settings.modal_request_timeout_s(),
    # One router owns rate, tracker, batch and Volume state.
    max_containers=1,
    min_containers=_settings.env_value("min_containers"),
    # A preempted router restarts empty: in-flight calls and batch ids are lost, so
    # KBOX_MCP_NONPREEMPTIBLE can ask for a router Modal does not preempt.
    nonpreemptible=_settings.env_value("nonpreemptible"),
    # Stable order: deploy env, build id, then auth (later secrets win). A page-only router has no
    # tokens; the container reads the same KBOX_PAGE_ONLY (baked), so it counts the same Secrets.
    secrets=[*_modal_prebuilt.function_secrets("mcp"), *gpu_app_state.router_secrets(),
             *(() if _settings.env_value("page_only")
               else (modal.Secret.from_name("kbox-mcp-tokens"),))],
    # The page keys' Volume only where the page link is on (KBOX_PAGE_ORIGINS, baked, so the
    # container counts the same mounts).
    volumes={_TASK_STORE_MOUNT: _TASK_STORE_VOLUME, _USAGE_MOUNT: _USAGE_VOLUME,
             **({_PAGE_KEYS_MOUNT: _PAGE_KEYS_VOLUME} if _settings.env_value("page_origins")
                else {})},
    # Modal's /root package mount could shadow the image's bytecode.
    include_source=False,
)
# Serialized inputs would let a stream block tool calls.
@modal.concurrent(max_inputs=100)
@modal.asgi_app(label=MCP_SERVER_LABEL)
def mcp_server():
    return _build_fastmcp_app()


#: server_status ``boot.module_ready``: this module and the image definitions it imports are in.
_MODULE_READY_AT = time.time()
