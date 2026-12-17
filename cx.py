# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["modal==1.5.5", "mcp==1.30.0"]
# ///
"""Use a CUDA Explorer installation from a shell or a local MCP client."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import time


NAMES = {"studio": "KernelScope", "kbox": "KernelBox"}
CLIENTS = ("json", "claude-code", "codex", "cursor")
# A build can take minutes on a busy server and a GPU run answers pending after
# 45 seconds, so a client should wait for as long as the adapter does.
TOOL_TIMEOUT_S = 600


def arguments(argv=None):
    # Parse shared options once, on either side of a subcommand. In particular,
    # appending --env or --kernelbox-only to a working example should be enough.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--config", metavar="PATH", help="private installation JSON, skips Modal workspace lookup")
    where.add_argument("--env", help="the name used with deploy.py --env")
    parser.add_argument("--kernelbox-only", action="store_true", help="use the standalone KernelBox deployment")
    role = parser.add_mutually_exclusive_group()
    for flag, label in NAMES.items():
        role.add_argument("--" + flag, dest="role", action="store_const", const=flag, help="select " + label)
    menu = parser.add_mutually_exclusive_group()
    menu.add_argument("--all-tools", dest="menu", action="store_const", const="all",
                      help="list every KernelScope tool")
    menu.add_argument("--sass-tools", dest="menu", action="store_const", const="sass",
                      help="list the compact KernelScope menu for SASS tuning (about 30 tools)")
    parser.add_argument("--boundary", choices=("modal", "local"), help="allow GPU work on this deployment")
    parser.add_argument("--gpu-type", metavar="CARD", help="card for GPU requests, for example L4")
    parser.add_argument("--timing", action="store_true", help="print elapsed times on stderr")
    parser.add_argument("--no-wait", action="store_true", help="return the first reply, even for a pending GPU job")
    options, command = parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(description=__doc__, parents=[parser], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="check the installed endpoints without requesting a GPU")
    commands.add_parser("measure", help="time two successive CPU requests to each selected server")
    tools = commands.add_parser("tools", help="list the tools on one server")
    tools.add_argument("contains", nargs="?", default="", help="part of a tool name")
    commands.add_parser("describe", help="show one tool's description and JSON schema").add_argument("name")
    call = commands.add_parser("call", help="invoke a tool once and print its JSON result")
    call.add_argument("name")
    call.add_argument("payload", nargs="?", default="{}", help="JSON object, @file.json or - for stdin")
    config = commands.add_parser("config", help="print an MCP configuration that reads the credentials by path")
    config.add_argument("--for", dest="client", choices=CLIENTS, default="json",
                        help="print the setup for one MCP client (default: the mcpServers JSON)")
    agent = commands.add_parser("agent-file", help="save a private Modal agent file for one server")
    agent.add_argument("destination", type=Path, help="new path outside this checkout")
    commands.add_parser("mcp", help="serve a single endpoint over stdio")
    args = parser.parse_args(command, namespace=options)
    if args.env is not None and (not re.fullmatch(r"[a-z][a-z0-9-]{0,39}", args.env)
                                 or args.env in ("main", "default", "production")):
        parser.error("use the environment name from deploy.py")
    if args.config is not None:
        if not args.config.strip():
            parser.error("give --config the path to your private installation or agent file")
        args.config = Path(args.config)
    if args.kernelbox_only and args.role == "studio":
        parser.error("a standalone KernelBox installation has no studio")
    if args.command == "agent-file":
        if not (args.role or args.kernelbox_only):
            parser.error("choose --studio, --kbox or --kernelbox-only for the agent file")
        if args.boundary or args.gpu_type or args.menu or args.no_wait:
            parser.error("choose GPU and tool options when using the file, not when creating it")
    if args.command != "config":
        args.client = "json"
    if bool(args.gpu_type) != bool(args.boundary):
        parser.error("choose --boundary and --gpu-type together")
    return args


def installation(args):
    from scripts.clients import session

    path = args.config
    if path is None:
        from scripts import modal_account as account
        env = args.env or ("cudaexplorer-kbox" if args.kernelbox_only else "cudaexplorer")
        try:
            path = account.conf_dir(account.workspace_name(), env) / "cudaexplorer.json"
        except account.Refused:
            raise SystemExit("Cannot select the Modal workspace. Sign in or use --config with the installation JSON.") from None
    path = path.expanduser().absolute()
    if not path.is_file():
        if args.config is not None:
            raise SystemExit("No file at --config. For a local studio, copy the latest CX_CONFIG line from "
                             "local.py on this server. For Modal, check the file path or run deploy.py info.")
        raise SystemExit("No installation file here. Use deploy.py info with the same environment or pass --config PATH.")
    explicit = args.config is not None
    clients, provider = session(path, allow_local=explicit, allow_agent=explicit)
    local_studio = "studio" in clients and own_studio(clients["studio"][1])
    if (args.role == "kbox" or args.kernelbox_only) and "kbox" not in clients:
        if local_studio and provider == "modal":
            raise SystemExit("This local studio uses a remote worker. For direct KernelBox calls use --kbox "
                             "with --config pointing to the original Modal installation file passed to --modal.")
        if local_studio:
            raise SystemExit("This local studio has no KernelBox server. Add --kbox-port 8766 to the "
                             "launcher command and use its new CX_CONFIG line.")
        raise SystemExit("This configuration includes only KernelScope. Use a KernelBox agent file or the "
                         "installation file from a GPU-enabled deployment.")
    if args.kernelbox_only and "studio" in clients:
        raise SystemExit("This environment includes the studio. Replace --kernelbox-only with --kbox "
                         "to reach its worker service.")
    if args.role:
        if args.role not in clients:
            raise SystemExit("This configuration includes only KernelBox. Use a KernelScope agent file or "
                             "a studio installation file to reach the editor.")
        clients = {args.role: clients[args.role]}
    args.cpu_only, args.provider = provider is None, provider
    if args.boundary:
        if provider is None:
            if local_studio:
                raise SystemExit("This studio runs on CPUs. Start it with --gpu or --modal to submit GPU work.")
            raise SystemExit("This installation runs on CPUs. Use uv run deploy.py --gpu L4 in the same "
                             "environment to add GPU workers.")
        if args.boundary != provider:
            raise SystemExit(f"The selected installation uses --boundary {provider}.")
    return path, clients


def client_config(args, path, clients):
    """Use the same environment that just ran this command, even from another working directory."""
    base = ["run", "--offline", "--no-project", "--script", str(Path(__file__).resolve()), "--config", str(path)]
    # MCP clients often start programs with a minimal environment. Preserve
    # custom uv installation paths without copying any account settings.
    env = {}
    if os.environ.get("UV_CACHE_DIR"):
        env["UV_CACHE_DIR"] = str(Path(os.environ["UV_CACHE_DIR"]).absolute())
    if os.environ.get("UV_PYTHON_INSTALL_DIR"):
        env["UV_PYTHON_INSTALL_DIR"] = str(Path(os.environ["UV_PYTHON_INSTALL_DIR"]).absolute())
    if args.boundary:
        base.extend(["--boundary", args.boundary, "--gpu-type", args.gpu_type])
    if args.menu:
        base.append(f"--{args.menu}-tools")
    suffix = f"-{args.env}" if args.env else ""
    return {"mcpServers": {
        NAMES[role].lower() + suffix: {
            "type": "stdio", "command": shutil.which("uv") or "uv", "args": [*base, "--" + role, "mcp"],
            **({"env": env} if env else {}),
        }
        for role in clients
    }}


def client_setup(servers, client):
    """The configuration for one client, from the mcpServers entries. Each format is the one in
    that client's own MCP documentation."""
    import shlex

    if client in ("json", "cursor"):
        # Cursor reads this object from .cursor/mcp.json or ~/.cursor/mcp.json.
        return json.dumps({"mcpServers": servers}, indent=2)
    if client == "claude-code":
        # A per-server timeout in milliseconds replaces MCP_TOOL_TIMEOUT for that server.
        return "\n".join(shlex.join(["claude", "mcp", "add-json", "--scope", "user", name,
                                     json.dumps({**entry, "timeout": TOOL_TIMEOUT_S * 1000})])
                         for name, entry in servers.items())
    # Codex reads TOML from ~/.codex/config.toml. Its defaults are 10 seconds to
    # start and 60 seconds per tool, which is too short for a first build.
    def text(value):
        # A JSON string is a TOML basic string, except for the surrogate pairs that
        # JSON uses for characters outside the BMP, so keep those characters as they are.
        return json.dumps(value, ensure_ascii=False)

    lines = []
    for name, entry in servers.items():
        lines += [f"[mcp_servers.{name}]", f"command = {text(entry['command'])}",
                  f"args = [{', '.join(map(text, entry['args']))}]"]
        if entry.get("env"):
            lines.append("env = { " + ", ".join(f"{key} = {text(value)}"
                                                for key, value in entry["env"].items()) + " }")
        lines += ["startup_timeout_sec = 30", f"tool_timeout_sec = {TOOL_TIMEOUT_S}", ""]
    return "\n".join(lines).rstrip()


def payload(text):
    try:
        if text.startswith("@"):
            text = Path(text[1:]).expanduser().read_text(encoding="utf-8")
        elif text == "-":
            text = sys.stdin.read()
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except (ValueError, OSError):
        pass
    raise SystemExit("Pass one JSON object, @file.json or - for stdin. Use describe TOOL to see the fields.")


def gpu_call(role, name, data):
    """Flag launches and changes to the lifetime of a GPU pool."""
    if role == "kbox":
        if name == "gpu_warm":
            return data.get("action") in ("boot", "set", "reset", "stop")
        return name in {"run_cubin", "run_cubin_batch", "submit_cubin_batch", "profile_cubin",
                        "profile_cubin_batch", "run_harness", "gpu_lease_prefetch", "compileiq_start"}
    if name in ("run", "sassrun", "project_run"):
        return data.get("dry_run") is not True and data.get("dry_run") != "submit"
    if name == "trace":
        return data.get("plan_only") is not True
    if name in ("ktime", "sass_trace"):
        if name == "ktime" and (data.get("check") is True or data.get("check") == "full"):
            return False
        return data.get("plan_only") is not True and data.get("dry_run") is not True
    if name in ("propose_version", "recompile", "recompile_upgrade"):
        return isinstance(data.get("early_run"), dict)
    if name in ("inline_sass", "sass_textedit"):
        return data.get("run") is not None
    if name == "climb":
        return data.get("action") in ("init", "try")
    return name in {"project_trace", "profile", "sass_capture", "crossval", "ref_compare",
                    "bench_pair", "sweep", "compileiq_start", "compileiq_validate"}


def checked(role, name, data, args):
    # gpu_warm status works without a card. Honor an explicit Modal selection
    # so the user inspects the same pool they would boot or stop.
    inspect_pool = role == "kbox" and name == "gpu_warm" and args.boundary == "modal"
    if not inspect_pool and not gpu_call(role, name, data):
        return data
    if getattr(args, "cpu_only", False) and not inspect_pool:
        raise ValueError(f"{name} runs on a GPU, and this installation has only CPUs. "
                         "Builds, SASS reading and editing still work here.")
    if not args.boundary and getattr(args, "provider", None) == "local":
        raise ValueError("GPU work needs an explicit choice. Put --boundary local --gpu-type CARD before "
                         "the command, with the default_gpu_type that cx.py status prints.")
    if not args.boundary:
        raise ValueError("GPU work needs an explicit choice. Put --boundary modal --gpu-type L4 "
                         "before the command, or use --boundary local with the dedicated server's card.")
    if data.get("gpu_type") not in (None, args.gpu_type):
        raise ValueError("The request's gpu_type differs from --gpu-type.")
    # The run attached to a build or an edit selects its own GPU.
    if name in ("inline_sass", "sass_textedit", "propose_version", "recompile", "recompile_upgrade"):
        key = "run" if name in ("inline_sass", "sass_textedit") else "early_run"
        run = data[key]
        if not isinstance(run, dict):
            raise ValueError(f"{key} must be a JSON object.")
        if run.get("gpu_type") not in (None, args.gpu_type):
            raise ValueError(f"{key}.gpu_type differs from --gpu-type.")
        return {**data, key: {**run, "gpu_type": args.gpu_type}}
    # A local trainer lease and a pinned campaign have no card argument.
    if name in ("gpu_lease_prefetch", "compileiq_validate"):
        return data
    return {**data, "gpu_type": args.gpu_type}


def check_studio_gpu(status, args):
    """The studio on a loopback port can change between two local sessions."""
    execution = status.get("execution") if isinstance(status, dict) else None
    if (not isinstance(execution, dict) or execution.get("cpu_only") is not False
            or execution.get("configured") is not True
            or execution.get("boundary_name") != args.boundary
            or execution.get("gpu_type") != args.gpu_type):
        raise ValueError("The live studio did not confirm this GPU and provider. "
                         "Check the current CX_CONFIG, run cx.py status and use the card printed by the launcher.")


def local_request(catalog, card, data):
    """The local server owns one board. Verify it before using its fixed default."""
    if (not isinstance(catalog, dict) or catalog.get("gpu_backend") != "local"
            or catalog.get("local_probe_error") or not catalog.get("omitted_gpu_type_runs_on")):
        raise ValueError("No local GPU is available. Check cx.py status and the server's GPU driver.")
    if not card or card != catalog.get("default_gpu_type") or data.get("gpu_type") not in (None, card):
        raise ValueError("This server runs on a different card. Set --gpu-type to the default reported by cx.py status.")
    # A standard client may run on the default but cannot choose a new board.
    return {key: value for key, value in data.items() if key != "gpu_type"}


def follow(role, tool, body):
    """Only look up the same request. A submitted batch is intentionally asynchronous."""
    if not isinstance(body, dict) or not body.get("pending"):
        return None
    if role == "kbox" and tool in (
        "run_cubin", "run_cubin_batch", "run_harness", "profile_cubin", "profile_cubin_batch",
    ) and body.get("submission_id"):
        return "batch_result", {"submission_id": body["submission_id"], "wait_s": 30}
    if role == "studio" and tool in (
        "run", "profile", "ktime", "sass_trace", "trace", "project_run", "project_trace",
    ) and body.get("id"):
        return "run_result", {"id": body["id"], "wait_s": 30}
    return None


def result_command(args, role, name, fields):
    """Keep only the installation selection and a lookup for this job."""
    import shlex

    command = ["uv", "run", "cx.py"]
    if args.config:
        path = str(args.config)
        command += ["--config", path] if not path.startswith("-") else ["--config=" + path]
    elif args.env:
        command += ["--env", args.env]
    command.append("--kernelbox-only" if args.kernelbox_only else "--" + role)
    if role == "studio" and args.menu:
        command.append(f"--{args.menu}-tools")
    return shlex.join([*command, "call", name, json.dumps(fields)])


def unpack(result):
    if result.structuredContent is not None:
        return result.structuredContent
    text = "\n".join(getattr(row, "text", "") for row in result.content)
    try:
        return json.loads(text)
    except ValueError:
        return {"error" if result.isError else "text": text}


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def time_note(args, label, start):
    if args.timing:
        print(f"{label} {time.perf_counter() - start:.3f} s", file=sys.stderr, flush=True)


def setup(args, start):
    """Import the MCP SDK while Modal looks up the active workspace."""
    if args.config is not None or args.command in ("config", "agent-file"):
        result = installation(args)
        time_note(args, "installation lookup", start)
        return result

    from concurrent.futures import ThreadPoolExecutor
    from importlib import import_module

    # Load Modal on the main thread before either SDK starts sharing imports.
    import_module("modal")

    def prepare_mcp():
        before = time.perf_counter()
        import_module("mcp")
        return time.perf_counter() - before

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cx-import") as pool:
        sdk = pool.submit(prepare_mcp)
        result = installation(args)
        time_note(args, "installation lookup", start)
        duration = sdk.result()
    if args.timing:
        print(f"MCP SDK import (overlaps lookup) {duration:.3f} s", file=sys.stderr, flush=True)
    return result


def endpoint(args, role, client):
    """The URL and token for one server, with the KernelScope menu that was asked for."""
    url, token = client
    return (url + f"?profile={args.menu}" if role == "studio" and args.menu else url), token


def local_endpoint(client):
    return bool(client and client[0].startswith("http://127.0.0.1:"))


def own_studio(token):
    """Whether a client's token is that of a local studio, which takes its caller for its owner: none, or the launch
    key a Mac's launcher made."""
    from scripts.clients import LaunchKey

    return token is None or isinstance(token, LaunchKey)


def auth_headers(token):
    """The headers that carry a client's token: a bearer token, or a local studio's launch key in its own header."""
    from core.rsi_core import launch_key, mcp
    from scripts.clients import LaunchKey

    if token is None:
        return {}
    return {launch_key.HEADER: str(token)} if isinstance(token, LaunchKey) else mcp.auth_headers(token)


def current(args, role, client):
    """A local studio removes its client file when it stops and writes new credentials to the
    same path when it starts again with the same port and data, perhaps in another mode. Read
    the file again for each request."""
    if not (args.config and local_endpoint(client)):
        return client
    from scripts.clients import session

    try:
        clients, provider = session(args.config.expanduser().absolute(), allow_local=True, allow_agent=True)
        client = clients[role]
    except (SystemExit, KeyError):
        raise LocalSessionEnded from None
    args.cpu_only, args.provider = provider is None, provider
    return client


class LocalSessionEnded(Exception):
    """The local launcher is not running, so its client record is gone."""


async def request(args, role, client, *, tool=None, data=None, times=None):
    client = current(args, role, client)
    importing = time.perf_counter()
    from core.rsi_core import mcp
    from mcp import ClientSession, types

    import_s = time.perf_counter() - importing
    if args.timing and import_s >= 0.001:
        print(f"client imports {import_s:.3f} s", file=sys.stderr, flush=True)
    url, token = endpoint(args, role, client)
    start = time.perf_counter()
    async with asyncio.timeout(600):
        headers = auth_headers(token)
        async with mcp.open_streams(url, headers, timeout_s=300, read_timeout_s=600) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                time_note(args, role + " connection and initialization", start)
                ready = time.perf_counter()
                if tool is None:
                    result = []
                    cursor = None
                    while True:
                        page = await session.list_tools(cursor=cursor)
                        result.extend(page.tools)
                        cursor = page.nextCursor
                        if not cursor:
                            break
                else:
                    # Forward the complete MCP result including structured content,
                    # errors and images. A call need not fetch a second tool catalog.
                    async def invoke(name, fields):
                        # The CLI reads structuredContent. Keep the extra text
                        # representation for MCP clients that only display it.
                        compact = role == "kbox" and args.command != "mcp"
                        meta = {mcp.STRUCTURED_ONLY_META: True} if compact else None
                        params = types.CallToolRequestParams(name=name, arguments=fields, _meta=meta)
                        return await session.send_request(
                            types.ClientRequest(types.CallToolRequest(params=params)),
                            types.CallToolResult)

                    if role == "studio" and own_studio(token) and gpu_call(role, tool, data or {}):
                        status_reply = await invoke("status", {"full": True})
                        try:
                            check_studio_gpu(None if status_reply.isError else unpack(status_reply), args)
                        except ValueError as exc:
                            return types.CallToolResult(
                                isError=True, content=[types.TextContent(type="text", text=str(exc))])
                    if args.boundary == "local" and role == "kbox" and gpu_call(role, tool, data or {}):
                        probe = await invoke("gpu_catalog", {})
                        try:
                            data = local_request(None if probe.isError else unpack(probe), args.gpu_type, data or {})
                        except ValueError as exc:
                            return types.CallToolResult(
                                isError=True, content=[types.TextContent(type="text", text=str(exc))])
                    result = await invoke(tool, data or {})
                    if args.command == "call" and not result.isError:
                        lookup = follow(role, tool, unpack(result))
                        if lookup:
                            name, fields = lookup
                            print("The job is running. To check it again, run\n"
                                  + result_command(args, role, name, fields), file=sys.stderr, flush=True)
                            while not args.no_wait and time.perf_counter() - start < 510:
                                result = await invoke(name, fields)
                                response = unpack(result)
                                if result.isError or not isinstance(response, dict) or not response.get("pending"):
                                    break
                                await asyncio.sleep(0.25)
                if times is not None:
                    end = time.perf_counter()
                    times.update(import_s=round(import_s, 4), connect_s=round(ready - start, 4), tool_s=round(end - ready, 4),
                                 elapsed_s=round(end - start, 4))
                time_note(args, role + " " + (tool or "list_tools"), ready)
                return result


def failed(role, exc, client=None):
    # The SDK raises from inside its task groups, so the cause can be nested.
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    if isinstance(exc, LocalSessionEnded):
        return ("The local studio is not running or still starting. Start local.py again with the same "
                "--port and --data, and this configuration works again.")
    from mcp import McpError
    from mcp.types import CONNECTION_CLOSED

    # The server answered with a protocol error, such as an unknown tool. Its
    # own text is the useful part. Such errors carry negative JSON-RPC codes.
    # The SDK raises the same class itself for a closed connection
    # (CONNECTION_CLOSED), a read timeout (408) and an HTTP 404 (32600, "Session
    # terminated"), and then a job may still run. Transport exceptions can
    # contain private URLs, so never echo those.
    code = exc.error.code if isinstance(exc, McpError) else None
    if code is not None and code < 0 and code != CONNECTION_CLOSED:
        return f"{NAMES[role]} refused the request: {exc.error.message}"
    hint = ("Check local.py on the server and use its current CX_CONFIG." if local_endpoint(client)
            else "Check the environment and the app logs.")
    what = f"did not answer ({type(exc).__name__})"
    if code == 32600:
        # A stopped app, a wrong URL, a restarted server or another program on the port.
        what = "answered 404 Not Found. Check that it is deployed and running at this URL"
    if type(exc).__name__ != "ConnectError":
        # Only a refused connection proves that nothing was sent.
        hint += " A submitted operation may still be running. Check its status before retrying."
    return f"{NAMES[role]} {what}. {hint}"


# What a client reads when the server does not answer in time at startup.
FALLBACK_INSTRUCTIONS = {
    "studio": "KernelScope builds CUDA kernels into saved projects and maps their SASS to source lines. "
              "Start with help {topic: \"start\"} and list_kernels. Refusals are {ok: false, code, error, "
              "hint}: follow the hint. The server did not answer when this adapter started, so its own "
              "instructions are missing; call help {topic: \"start\"} for them.",
    "kbox": "KernelBox compiles and runs CUDA kernels and cubins on GPUs, one request at a time. "
            "Start with kbox_help() and server_status. Runs and profiles use a GPU, which costs money on "
            "Modal. The server did not answer when this adapter started, so its own instructions are missing.",
}


async def opening(args, role, client, timeout_s=5):
    """The server's own instructions and version, so the client sees what a direct connection
    would. Bounded, since some clients wait only 10 seconds for an adapter to start."""
    from core.rsi_core import mcp
    from mcp import ClientSession

    url, token = endpoint(args, role, client)
    try:
        async with asyncio.timeout(timeout_s):
            headers = auth_headers(token)
            async with mcp.open_streams(url, headers, timeout_s=timeout_s, read_timeout_s=timeout_s) as streams:
                async with ClientSession(*streams) as session:
                    reply = await session.initialize()
                    return reply.instructions or FALLBACK_INSTRUCTIONS[role], reply.serverInfo.version
    except Exception:
        return FALLBACK_INSTRUCTIONS[role], None


async def stdio(args, role, client):
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    # A long-lived local client should not hold open a streaming HTTP request
    # and keep a remote container awake while the user is idle.
    instructions, version = await opening(args, role, client)
    server = Server(NAMES[role], version=version, instructions=instructions)

    @server.list_tools()
    async def tools():
        try:
            return await request(args, role, client)
        except Exception as exc:
            raise RuntimeError(failed(role, exc, client)) from None

    @server.call_tool()
    async def call(name, arguments):
        try:
            current(args, role, client)
            data = checked(role, name, arguments, args)
        except ValueError as exc:
            return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text=str(exc))])
        except LocalSessionEnded as exc:
            return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text=failed(role, exc))])
        try:
            return await request(args, role, client, tool=name, data=data)
        except Exception as exc:
            message = failed(role, exc, client)
            return types.CallToolResult(isError=True, content=[types.TextContent(type="text", text=message)])

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def timing_fields(data):
    """Copy only known durations, sizes and cache flags. A result can include user code."""
    import math

    def pick(obj, keys):
        if not isinstance(obj, dict):
            return {}
        return {k: obj[k] for k in keys.split()
                if type(obj.get(k)) in (float, int) and math.isfinite(obj[k]) and obj[k] >= 0}

    fields = pick(data, "total_s setup_s kbox_queue_s modal_queue_s gpu_active_s handler_duration_s bench_overhead_s "
                  "elapsed_ms server_ms build_ms run_ms persist_ms record_ms")
    if not isinstance(data, dict):
        return fields
    studio = pick(data.get("studio_start"), "image_s container_to_app_s settings_s lease_s clocks_s "
                  "volume_reload_s restore_checks_s manifest_s manifest_read_s prepare_store_s path_check_s "
                  "unpack_s archive_bytes archive_read_s archive_wait_s archive_verify_s archive_decode_s "
                  "copy_files_s metadata_s restore_s seed_examples_s "
                  "viewer_s serves_s door_s total_s restored_files packed_files")
    if studio:
        fields["studio_start"] = studio
    boot = data.get("boot")
    if isinstance(boot, dict):
        phases = pick(boot.get("startup"), "total_s import_kbox_mcp_s register_tools_s configure_backends_s "
                      "init_server_s start_lookups_s store_wait_s spend_wait_s task_store_init_s "
                      "load_tokens_s make_asgi_s auth_wrap_s")
        stamps = pick(boot, "container_start image_ready app_ready")
        for label, end in (("image_s", "image_ready"), ("container_to_app_s", "app_ready")):
            if end in stamps and "container_start" in stamps and stamps[end] >= stamps["container_start"]:
                phases[label] = round(stamps[end] - stamps["container_start"], 4)
        if phases:
            fields["router_start"] = phases

    times = data.get("timings")
    # Direct KernelBox batches repeat dispatch measurements in each item.
    # Use the server's totals, and one item for the worker startup breakdown.
    results = data.get("results")
    if (isinstance(results, list) and results and type(data.get("count")) is int
            and data["count"] == len(results) and "submission_id" in data):
        fields.update(pick(data, "duration_s server_s worker_s queue_wait_s"))
        fields["batch"] = {"items": len(results)}
        if isinstance(results[0], dict):
            times = results[0].get("timings")
    # KernelScope puts the two sides of a comparison in one batch. Its worker
    # record covers a representative item. The totals come from batch_timing.
    execution = data.get("execution")
    if isinstance(execution, dict):
        fields.update(pick(execution, "duration_s handler_duration_s server_s queue_wait_s worker_s"))
        batch = pick(execution.get("batch_timing"), "items container_calls modal_queue_ms gpu_active_ms "
                     "worker_ms run_ms seed_ms layout_ms readback_ms bench_overhead_ms")
        if batch:
            fields["batch"] = batch
        if isinstance(execution.get("worker_timings"), dict):
            times = execution["worker_timings"]
    if isinstance(times, dict):
        worker = pick(times, "modal_spawn_s modal_wait_s modal_sched_s modal_return_s modal_queue_s "
                      "container_total_s session_s compiled_s run_s readback_s numscope_s reference_compare_s "
                      "task_store_spill_s modal_inline_zlib_bytes")
        container = times.get("container")
        if isinstance(container, dict):
            worker.update(pick(container, "enter_s boot_calls"))
            boot = container.get("boot")
            worker.update(pick(boot, "load_s driver_s"))
            if isinstance(boot, dict) and boot.get("snapshot") in ("off", "restored", "taken"):
                worker["snapshot"] = boot["snapshot"]
            # After gpu_warm boot the first real call can have both flags false.
            for flag in ("cold", "reused", "warm_at_submit"):
                if type(container.get(flag)) is bool:
                    worker[flag] = container[flag]
        if worker:
            fields["worker"] = worker
    return fields


async def measure(args, role, client):
    """Compare two short-lived clients, the way two successive CLI commands use a server."""
    name = "server_status" if role == "kbox" else "status"
    readings = []
    for attempt in ("first", "repeat"):
        times = {}
        try:
            result = await request(args, role, client, tool=name,
                                   data={"full": True} if role == "studio" else {}, times=times)
            data = unpack(result)
            if result.isError or not isinstance(data, dict) or data.get("ok") is False:
                raise RuntimeError
        except Exception as exc:
            return role, {"error": failed(role, exc, client), "completed": readings}
        readings.append({"request": attempt, **times, **timing_fields(data)})
    return role, {"tool": name, "requests": readings}


async def status(args, role, client):
    try:
        if role == "studio":
            result = await request(args, role, client, tool="status", data={"full": True})
            body = unpack(result)
            execution = body["execution"]
            fields = {"cpu_only": execution["cpu_only"], "targets": execution["compile_arches"],
                      "cuda_only": execution["cuda_only_arches"]}
            if fields["cuda_only"] and execution.get("cuda_only_reason"):
                fields["cuda_only_reason"] = execution["cuda_only_reason"]
            # A Studio agent may have no KernelBox credential. Read the saved
            # default from this Studio even when the server also offers other targets.
            active = fields["cpu_only"] is False and execution.get("configured", True) is True
            for key, name in (("backend", "boundary_name"), ("default_gpu_type", "gpu_type")):
                value = execution.get(name) if active else None
                fields[key] = value if isinstance(value, str) and value.strip() else None
        else:
            result = await request(args, role, client, tool="gpu_catalog")
            body = unpack(result)
            local = local_endpoint(client)
            target = body.get("omitted_gpu_type_runs_on")
            fields = {"backend": "local" if local else "modal",
                      "default_gpu_type": body.get("default_gpu_type"), "omitted_gpu_type_runs_on": target}
            if local:
                available = body.get("gpu_backend") == "local" and bool(target) and not body.get("local_probe_error")
                fields["gpu_available"] = available
                if not available:
                    fields.update(default_gpu_type=None, omitted_gpu_type_runs_on=None,
                                  note="The server is reachable. No local GPU is available.")
        if result.isError or body.get("ok") is False:
            raise RuntimeError
        return role, fields
    except Exception as exc:
        return role, {"error": failed(role, exc, client)}


async def main(args, path, clients):
    if args.command == "config":
        print(client_setup(client_config(args, path, clients)["mcpServers"], args.client))
        return 0
    if args.command in ("status", "measure"):
        check = status if args.command == "status" else measure
        results = dict(await asyncio.gather(*(check(args, role, client) for role, client in clients.items())))
        print_json(results)
        return int(any("error" in item for item in results.values()))

    if len(clients) != 1:
        raise SystemExit("Choose --studio for a saved project or --kbox for direct kernel requests "
                         f"before {args.command}.")
    role = next(iter(clients))
    client = clients[role]
    if args.command == "agent-file":
        from scripts.clients import write_agent_file

        saved = write_agent_file(path, role, args.destination.expanduser().absolute())
        print(f"Saved private {NAMES[role]} agent access to {saved}. Keep this file out of Git.")
        return 0
    if args.command == "mcp":
        await stdio(args, role, client)
        return 0
    if args.command == "call":
        try:
            data = checked(role, args.name, payload(args.payload), args)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    try:
        if args.command == "call":
            reply = await request(args, role, client, tool=args.name, data=data)
            result = unpack(reply)
            if args.timing and (info := timing_fields(result)):
                print("Server timings " + json.dumps(info, sort_keys=True), file=sys.stderr)
            print_json(result)
            return int(reply.isError or (isinstance(result, dict) and result.get("ok") is False))
        tools = await request(args, role, client)
    except Exception as exc:
        raise SystemExit(failed(role, exc, client)) from None
    if args.command == "tools":
        print("\n".join(sorted(t.name for t in tools if args.contains.lower() in t.name.lower())))
        if role == "studio" and args.menu != "all":
            print("Add --all-tools to list every KernelScope tool.", file=sys.stderr)
        return 0
    if role == "studio" and args.menu != "all" and args.name not in {tool.name for tool in tools}:
        # Every tool stays callable. The smaller menus only leave some out.
        args.menu = "all"
        try:
            tools = await request(args, role, client)
        except Exception as exc:
            raise SystemExit(failed(role, exc, client)) from None
    for tool in tools:
        if tool.name == args.name:
            print_json(tool.model_dump(mode="json", exclude_none=True))
            return 0
    raise SystemExit(f"{NAMES[role]} did not list {args.name!r}. Try tools or select the other server.")


def run():
    start = time.perf_counter()
    logging.disable(logging.CRITICAL)
    args = arguments()
    try:
        path, clients = setup(args, start)
        return asyncio.run(main(args, path, clients))
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 1
    finally:
        time_note(args, "total", start)


if __name__ == "__main__":
    sys.exit(run())
