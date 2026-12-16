"""The tool names and arguments that agents see from KernelBox MCP and KernelScope MCP.

mcp_tools.json records each tool's arguments as name:type, with * after a required name.
After a deliberate change, rewrite it with UPDATE_SNAPSHOT=1 make test and review the diff.
"""
import asyncio
import json
import os
from pathlib import Path

SNAPSHOT = Path(__file__).with_name("mcp_tools.json")


def kind(spec):
    if "type" in spec:
        return "|".join(spec["type"]) if isinstance(spec["type"], list) else spec["type"]
    for key in ("anyOf", "oneOf"):
        if key in spec:
            return "|".join(sorted({kind(option) for option in spec[key]}))
    return "enum" if "enum" in spec else "any"


def arguments(schema):
    required = set(schema.get("required", ()))
    return " ".join(f"{name}{'*' if name in required else ''}:{kind(spec)}"
                    for name, spec in sorted(schema.get("properties", {}).items()))


def surfaces():
    from kernelbox.mcp.app import create_app
    from lineinfo_split.serve import mcp_binding

    kernelbox = asyncio.run(create_app().list_tools())
    kernelscope = mcp_binding.listed_tools(mcp_binding.tool_catalog())
    return {"kernelbox": {tool.name: arguments(tool.inputSchema) for tool in kernelbox},
            "kernelscope": {tool["name"]: arguments(tool["inputSchema"]) for tool in kernelscope}}


def test_tool_names_and_arguments_match_the_snapshot():
    now = surfaces()
    if os.environ.get("UPDATE_SNAPSHOT"):
        SNAPSHOT.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
    expected = json.loads(SNAPSHOT.read_text())
    changes = [f"{server} {name}: {expected[server].get(name)} -> {now[server].get(name)}"
               for server in expected for name in sorted(expected[server].keys() | now[server].keys())
               if expected[server].get(name) != now[server].get(name)]
    assert not changes, ("The MCP tools changed. If you meant it, rerun with UPDATE_SNAPSHOT=1 and commit "
                         "mcp_tools.json.\n" + "\n".join(changes))
