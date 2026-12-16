# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mcp==1.30.0"]
# ///
"""Read the configuration printed by cx.py config and query each server without starting a GPU."""
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def check(name, config):
    params = StdioServerParameters(**config)
    async with stdio_client(params) as streams:
        async with ClientSession(*streams) as client:
            opening = (await client.initialize()).instructions or ""
            tools = await client.list_tools()
            available = {tool.name for tool in tools.tools}
            # Every KernelScope menu lists propose_version, and every tool stays callable.
            studio = "propose_version" in available
            if studio:
                reply = await client.call_tool("list_kernels", {"limit": 3})
            elif "gpu_catalog" in available:
                reply = await client.call_tool("gpu_catalog", {})
            else:
                raise RuntimeError("Expected a KernelScope or KernelBox server.")

            if reply.isError:
                raise RuntimeError("The tool reported an error.")
            data = reply.structuredContent or json.loads(reply.content[0].text)
            if data.get("ok") is False:
                raise RuntimeError("The request failed.")
            if studio:
                summary = f"You have {data['total']} saved kernels."
            else:
                target = data.get("omitted_gpu_type_runs_on")
                summary = f"Default GPU is {target}." if target else "No default GPU is available."
            return f"{name} offers {len(tools.tools)} tools.\n{summary}\nIts instructions begin: {opening[:80]}"


async def main():
    try:
        servers = json.load(sys.stdin)["mcpServers"]
    except (ValueError, TypeError, KeyError):
        servers = None
    if not isinstance(servers, dict) or not servers:
        raise SystemExit("No servers found. Use the output from uv run cx.py config.")
    # Start both services together and print in configuration order. One
    # unavailable service should not hide the other service's result.
    results = await asyncio.gather(*(check(name, config) for name, config in servers.items()),
                                   return_exceptions=True)
    failed = []
    for name, result in zip(servers, results):
        if isinstance(result, BaseException):
            while isinstance(result, BaseExceptionGroup) and len(result.exceptions) == 1:
                result = result.exceptions[0]
            print(f"{name}: {type(result).__name__}: {result}", file=sys.stderr, flush=True)
            failed.append(name)
        else:
            print(result, flush=True)
    if failed:
        raise SystemExit(f"Could not query {', '.join(failed)}. Try uv run cx.py status with the same options.")


if __name__ == "__main__":
    asyncio.run(main())
