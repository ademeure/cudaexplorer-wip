#!/usr/bin/env python3
"""``kbox mcp --selftest``: a client-side health probe of the MCP/Modal boundary,
spending no GPU time.

Each check is ``ok``, ``FAIL`` or ``UNMEASURABLE`` (exit 0, 1, 2); a run that
measured nothing exits 2, never 0. Two negative controls (no token, a bogus
token) must get 401, or a probe could not tell "auth works" from "auth is off".
``tool_parity`` compares the live local FastMCP registry with the deployed
tools: a tool only this tree has fails at use, so it FAILs unless
``mcp_boundary_ack.json`` states its cause (a stale ack fails too). A token
file's tier is a label: the tier is observed from which admin gate fires, and
if no agent is ever refused the gate is unmeasured (docs/VERIFY_THE_ARTEFACT.md).
Tokens print only as HMAC fingerprints, and the finished report is scanned
for every known secret before it is written.
"""
from __future__ import annotations

from types import MappingProxyType

import argparse
import asyncio
import hashlib
import hmac
import json
import secrets
import stat
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from kernelbox.mcp import auth
from kernelbox.mcp.settings import env_value

KERNELBOX_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = KERNELBOX_ROOT / "scripts"
TOOLS_DIR = KERNELBOX_ROOT / "tools"
ACK_PATH = TOOLS_DIR / "mcp_boundary_ack.json"


def default_token_files() -> tuple:
    """After --token-file and KBOX_MCP_TOKEN_FILE: tokens.json in the config
    directory, then the bare-token file ``_kbox_mcp.py`` falls back to."""
    from rsi_core import mcp as _mcp
    return (Path(_mcp.config_dir()) / "tokens.json", KERNELBOX_ROOT / ".kbox_mcp_token")


OK = "ok"
FAIL = "FAIL"
UNMEASURABLE = "UNMEASURABLE"

EXIT_CODES = MappingProxyType({OK: 0, FAIL: 1, UNMEASURABLE: 2})

# Fixed and not secret: fingerprints stay comparable across runs and machines.
_FINGERPRINT_SALT = b"kbox-mcp-selftest-fingerprint-v1"

_DENIAL_MARKER = "Admin access required"


def fingerprint(token: str) -> str:
    digest = hmac.new(_FINGERPRINT_SALT, token.encode("utf-8"),
                      hashlib.sha256).hexdigest()
    return digest[:8]


def parse_denied_tier(text: str) -> str | None:
    """The tier an admin-gate refusal names (the server's verdict on the token
    presented), or None if ``text`` is not a refusal."""
    if not text or _DENIAL_MARKER not in text:
        return None
    marker = "your tier: '"
    start = text.find(marker)
    if start < 0:
        return ""          # refused, but the tier was not named
    start += len(marker)
    end = text.find("'", start)
    if end < 0:
        return ""
    return text[start:end]


def aggregate(outcomes) -> str:
    """FAIL beats UNMEASURABLE beats ok; an empty run is UNMEASURABLE, never ok."""
    outcomes = list(outcomes)
    if not outcomes:
        return UNMEASURABLE
    if FAIL in outcomes:
        return FAIL
    if UNMEASURABLE in outcomes:
        return UNMEASURABLE
    return OK


def exit_code_for(verdict: str) -> int:
    return EXIT_CODES[verdict]


def redaction_violations(text: str, secrets_seen) -> list[str]:
    """Fingerprints of any secret that literally appears in ``text``."""
    hits = []
    for value in secrets_seen:
        if value and value in text:
            hits.append(fingerprint(value))
    return hits


def mode_findings(mode: int) -> list[str]:
    """A token file's permission defects (a measured FAIL); empty when fine."""
    out = []
    if mode & stat.S_IRWXG:
        out.append(f"group bits set (mode {mode & 0o777:04o}); expected 0600")
    if mode & stat.S_IRWXO:
        out.append(f"other bits set (mode {mode & 0o777:04o}); expected 0600")
    return out


@dataclass
class Agent:
    """One credential to present; ``claimed_tier`` is the file's label, never evidence."""
    name: str
    token: str
    claimed_tier: str | None
    source: str

    @property
    def fp(self) -> str:
        return fingerprint(self.token)


def parse_token_file(text: str, source: str) -> tuple[list[Agent], list[str]]:
    """``(agents, problems)`` for the full form ``{"agents": {name: {token,
    tier}}}``, the simple form ``{token: agent_id}`` (all standard) or a bare token."""
    problems: list[str] = []
    stripped = text.strip()
    if not stripped:
        return [], ["file is empty"]
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as exc:
        if "\n" not in stripped and " " not in stripped:
            return [Agent(name="<bare-token-file>", token=stripped,
                          claimed_tier=None, source=source)], []
        return [], [f"not JSON and not a bare token: {exc}"]

    agents: list[Agent] = []
    if isinstance(data, dict) and isinstance(data.get("agents"), dict):
        for name, info in sorted(data["agents"].items()):
            if not isinstance(info, dict):
                problems.append(f"agents[{name!r}] is not an object")
                continue
            token = str(info.get("token") or "").strip()
            if not token:
                problems.append(f"agents[{name!r}] has no token")
                continue
            tier = info.get("tier")
            agents.append(Agent(name=str(name), token=token,
                                claimed_tier=str(tier) if tier else None,
                                source=source))
    elif isinstance(data, dict):
        for token, name in sorted(data.items(), key=lambda kv: str(kv[1])):
            token = str(token).strip()
            if not token:
                problems.append("empty token key in simple-format file")
                continue
            agents.append(Agent(name=str(name), token=token,
                                claimed_tier="standard", source=source))
    else:
        problems.append(f"top-level JSON is {type(data).__name__}, "
                        f"expected an object")
    if not agents and not problems:
        problems.append("no agents found")
    return agents, problems


def load_ack(path: Path) -> tuple[dict[str, dict], list[str]]:
    """``({tool: entry}, problems)``; an entry without a stated reason is a
    problem, not an acknowledgement."""
    problems: list[str] = []
    if not path.exists():
        return {}, []
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {}, [f"{path.name}: unreadable ({exc})"]
    raw = data.get("local_only_tools") if isinstance(data, dict) else None
    if raw is None:
        return {}, []
    if not isinstance(raw, dict):
        return {}, [f"{path.name}: local_only_tools must be an object"]
    good: dict[str, dict] = {}
    for tool, entry in sorted(raw.items()):
        if not isinstance(entry, dict) or not str(entry.get("reason") or "").strip():
            problems.append(
                f"{path.name}: ack for {tool!r} has no stated cause "
                f"— an absence with no stated cause is a bug or a lie")
            continue
        good[str(tool)] = entry
    return good, problems


def classify_tool_parity(local: set[str], deployed: set[str],
                         ack: dict[str, dict]) -> dict:
    """An unacknowledged local-only tool or a stale ack fails; a deployed-only
    tool breaks nothing here and is only reported."""
    local_only = sorted(local - deployed)
    deployed_only = sorted(deployed - local)
    unacked = sorted(t for t in local_only if t not in ack)
    acked = sorted(t for t in local_only if t in ack)
    stale = sorted(t for t in ack if t not in set(local_only))
    if not local:
        # An empty local registry would compare clean against anything.
        outcome = FAIL
    elif unacked or stale:
        outcome = FAIL
    else:
        outcome = OK
    return {
        "outcome": outcome,
        "local_only": local_only,
        "deployed_only": deployed_only,
        "unacked": unacked,
        "acked": acked,
        "stale_ack": stale,
    }


def classify_tier(claimed: str | None, reported: str | None,
                  observed: str | None) -> tuple[str, str]:
    """``(outcome, sentence)``: only ``observed`` comes from behaviour (which
    gate fired); ``reported`` (server_status) and ``claimed`` (the file) are accounts."""
    if observed is None:
        return UNMEASURABLE, (
            "no gate outcome observed (the admin-gated probe tool was not "
            "usable) — tier not confirmed by behaviour")
    parts = [f"observed={observed}"]
    if reported:
        parts.append(f"server_status={reported}")
    if claimed:
        parts.append(f"file-label={claimed}")
    disagree = []
    if reported and reported != observed:
        disagree.append(f"server_status says {reported!r} but the gate "
                        f"behaved as {observed!r}")
    if claimed and claimed != observed:
        disagree.append(f"token file labels this agent {claimed!r} but the "
                        f"gate behaved as {observed!r}")
    if disagree:
        return FAIL, "; ".join(disagree) + f"  [{', '.join(parts)}]"
    return OK, ", ".join(parts)


@dataclass
class Check:
    name: str
    outcome: str
    summary: str
    detail: list[str] = field(default_factory=list)


@dataclass
class Report:
    header: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)

    def add(self, name, outcome, summary, detail=None) -> Check:
        chk = Check(name, outcome, summary, list(detail or []))
        self.checks.append(chk)
        return chk

    @property
    def verdict(self) -> str:
        return aggregate(c.outcome for c in self.checks)

    def render(self) -> str:
        width = max([len(c.name) for c in self.checks] + [4])
        lines = ["kbox mcp --selftest — MCP/Modal boundary health probe", ""]
        lines += self.header
        if self.header:
            lines.append("")
        for chk in self.checks:
            lines.append(f"[{chk.outcome:<13}] {chk.name:<{width}}  "
                         f"{chk.summary}")
            for det in chk.detail:
                lines.append(" " * (width + 18) + det)
        lines.append("")
        if not self.checks:
            lines.append("no checks executed — nothing was measured")
        lines.append(f"VERDICT: {self.verdict}  "
                     f"(exit {exit_code_for(self.verdict)})")
        return "\n".join(lines)

    def as_json(self) -> dict:
        return {
            "verdict": self.verdict,
            "exit_code": exit_code_for(self.verdict),
            "header": self.header,
            "checks": [
                {"name": c.name, "outcome": c.outcome,
                 "summary": c.summary, "detail": c.detail}
                for c in self.checks
            ],
        }


def _http(url: str, headers: dict | None, timeout: float,
          method: str = "GET", body: bytes | None = None) -> tuple[int, dict, str]:
    """``(status, headers, body)``: a 401 is a result here, so only transport failures raise."""
    req = urllib.request.Request(url, data=body, headers=headers or {},
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(4096).decode("utf-8", "replace")
            return resp.status, dict(resp.headers), body
    except urllib.error.HTTPError as exc:
        body = exc.read(4096).decode("utf-8", "replace")
        return exc.code, dict(exc.headers or {}), body


def describe_exc(exc: BaseException, _depth: int = 0) -> str:
    """The leaf causes: anyio/mcp wrap every transport failure in a TaskGroup
    whose own message hides the fault."""
    subs = getattr(exc, "exceptions", None)
    if subs and _depth < 6:
        inner = "; ".join(describe_exc(s, _depth + 1) for s in subs)
        return inner or f"{type(exc).__name__}: {exc}"
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def header_value(headers: dict, name: str) -> str:
    """Case-insensitive: HTTP/2 lowercases field names."""
    wanted = name.lower()
    for key, value in (headers or {}).items():
        if str(key).lower() == wanted:
            return str(value)
    return ""


def _origin(url: str) -> str:
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"not an absolute http(s) URL: {url!r}")
    return f"{parts.scheme}://{parts.netloc}"


def _ensure_scripts_importable() -> None:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))


def _result_text(res) -> str:
    parts = []
    for item in (getattr(res, "content", None) or []):
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


def _result_payload(res) -> dict | None:
    struct = getattr(res, "structuredContent", None)
    if isinstance(struct, dict):
        return struct
    text = _result_text(res)
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class AgentProbe:
    """What one agent's credential measured, in one session."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.error: str | None = None
        self.server: str | None = None
        self.handshake_s: float | None = None
        self.tools: set[str] | None = None
        self.reported_tier: str | None = None
        self.observed_tier: str | None = None
        self.gate_note: str = ""


async def _probe_agent(url: str, agent: Agent, *, timeout: float,
                       gate_tool: str) -> AgentProbe:
    _ensure_scripts_importable()
    from mcp import ClientSession
    from mcp_compat import open_streams   # the ONE mcp 1.x/2.0 transport shim

    out = AgentProbe(agent)
    headers = {"Authorization": f"Bearer {agent.token}"}
    t0 = time.monotonic()
    try:
        async with open_streams(url, headers=headers, timeout_s=timeout) as (r, w):
            async with ClientSession(r, w) as session:
                init = await session.initialize()
                out.handshake_s = time.monotonic() - t0
                info = getattr(init, "server_info", None) or getattr(
                    init, "serverInfo", None)
                if info is not None:
                    out.server = f"{getattr(info, 'name', '?')} " \
                                 f"{getattr(info, 'version', '?')}"

                listing = await session.list_tools()
                out.tools = {t.name for t in listing.tools}

                try:
                    status = _result_payload(
                        await session.call_tool("server_status", {}))
                    if isinstance(status, dict):
                        tier = status.get("your_tier")
                        out.reported_tier = str(tier) if tier else None
                except Exception as exc:                       # noqa: BLE001
                    out.gate_note = ("server_status failed: "
                                     + describe_exc(exc))

                # Which gate fires: a read-only call, wanted for its refusal, not its data.
                if out.tools and gate_tool in out.tools:
                    try:
                        res = await session.call_tool(
                            gate_tool, {"include_all": True, "limit": 1})
                        denied = parse_denied_tier(_result_text(res))
                        if denied is not None:
                            out.observed_tier = denied or "non-admin"
                        else:
                            out.observed_tier = "admin"
                    except Exception as exc:                   # noqa: BLE001
                        out.gate_note = (f"{gate_tool} probe raised "
                                         + describe_exc(exc))
                else:
                    out.gate_note = (f"{gate_tool} is not offered by the "
                                     f"deployed server")
    except Exception as exc:                                   # noqa: BLE001
        out.error = describe_exc(exc)
    return out


def local_tool_names(server=None) -> set[str]:
    """The tools this tree registers, from the live FastMCP registry; empty
    (a FAIL) rather than a guess."""
    if server is None:
        try:
            from kernelbox.mcp import app as module  # noqa: PLC0415
        except Exception:                               # noqa: BLE001
            module = None
        server = module.create_app() if module else None
    if server is None:
        return set()
    manager = getattr(server, "_tool_manager", None)
    lister = getattr(manager, "list_tools", None) or getattr(
        server, "list_tools", None)
    if lister is None:
        return set()
    tools = lister()
    if asyncio.iscoroutine(tools):
        tools = asyncio.run(tools)
    # A deployment lists an optional tool only where it works, so compare the others.
    from kernelbox.mcp.tools.registry import OPTIONAL  # noqa: PLC0415
    return {t.name for t in tools} - OPTIONAL


def resolve_token_file(explicit: str | None) -> tuple[Path | None, str]:
    """``(path, source)``; path is None when no candidate exists on disk."""
    if explicit:
        return Path(explicit).expanduser(), "--token-file"
    env = (env_value("mcp_token_file") or "").strip()
    if env:
        return Path(env).expanduser(), "KBOX_MCP_TOKEN_FILE"
    for cand in default_token_files():
        path = Path(cand).expanduser()
        if path.exists():
            return path, "default location"
    return None, "no candidate found"


def resolve_url(explicit: str | None) -> tuple[str | None, str]:
    """``(url, source)``: --url, KBOX_MCP_URL, then the standard config; else
    ``(None, why)``: an unconfigured run is unmeasured, never pointed at a live host."""
    if explicit:
        return explicit, "--url"
    env = (env_value("mcp_url") or "").strip()
    if env:
        return env, "KBOX_MCP_URL"
    try:
        from rsi_core import mcp as _mcp
        if _mcp.offline_reason() is not None:
            return None, "KBOX_MCP_OFFLINE is set"
        url = (_mcp.endpoint_url() or "").strip()
    except Exception:                          # noqa: BLE001 - a bad config is "not configured"
        url = ""
    if url:
        from urllib.parse import urlsplit
        parts = urlsplit(url)
        if parts.username or parts.password or parts.query or parts.fragment:
            # The report would print it: refuse by name, without the value.
            return None, ("the configured URL carries credentials (userinfo or a query); put the "
                          "token in the token file, not in the URL")
        return url, "the standard MCP configuration (boundary / config directory)"
    return None, "unresolved"


def run_probe(args) -> Report:
    report = Report()
    secrets_seen: list[str] = []

    token_path, token_src = resolve_token_file(args.token_file)
    agents: list[Agent] = []
    if token_path is None or not token_path.exists():
        where = ([f"{token_src} names {token_path}, which does not exist"]
                 if token_path is not None else
                 ["tried: " + ", ".join(str(Path(p).expanduser())
                                        for p in default_token_files())])
        report.add(
            "token_file", UNMEASURABLE, "no token file found",
            where + ["an absent credential is not a healthy boundary and not "
                     "a broken one — it is an unmeasured one"])
    else:
        st = token_path.stat()
        problems = mode_findings(st.st_mode)
        parsed, parse_problems = parse_token_file(
            token_path.read_text(), str(token_path))
        problems += parse_problems
        agents = parsed
        detail = [f"path: {token_path}  (source: {token_src}, "
                  f"mode {st.st_mode & 0o777:04o})"]
        for agent in agents:
            label = agent.claimed_tier or "<no tier label>"
            detail.append(f"agent {agent.name!r}  fp={agent.fp}  "
                          f"file-label tier={label}  "
                          f"(label only — confirmed below by behaviour)")
        for prob in problems:
            detail.append(f"PROBLEM: {prob}")
        if not agents:
            report.add("token_file", UNMEASURABLE,
                       "token file present but yielded no usable credential",
                       detail)
        elif problems:
            report.add("token_file", FAIL,
                       f"{len(agents)} agent(s), {len(problems)} problem(s)",
                       detail)
        else:
            report.add("token_file", OK,
                       "agents: " + ", ".join(sorted(a.name for a in agents)),
                       detail)

    env_token = (auth.env_tokens()["KBOX_MCP_TOKEN"] or "").strip()
    if env_token:
        known = {a.fp: a.name for a in agents}
        fp = fingerprint(env_token)
        match = known.get(fp)
        note = (f"matches file agent {match!r}" if match
                else "does NOT match any agent in the token file")
        report.add("env_token", OK if match else UNMEASURABLE,
                   f"KBOX_MCP_TOKEN is set (fp={fp}) — {note}",
                   [] if match else
                   ["kbox_status.py and the other scripts read KBOX_MCP_TOKEN, so "
                    "an env token the file does not describe carries no "
                    "discoverable tier"])
        if not any(a.token == env_token for a in agents):
            agents.append(Agent(name="env:KBOX_MCP_TOKEN", token=env_token,
                                claimed_tier=None, source="KBOX_MCP_TOKEN"))
    secrets_seen.extend(a.token for a in agents)

    url, url_src = resolve_url(args.url)
    if not url:
        report.add("url", UNMEASURABLE, "no MCP URL resolved",
                   [f"({url_src})", "pass --url, set KBOX_MCP_URL, select a boundary "
                    "(KBOX_MCP_BOUNDARY) or put a url in KBOX_MCP_CONFIG_DIR"])
        return _finish(report, secrets_seen)        # redaction runs on EVERY exit
    try:
        origin = _origin(url)
    except ValueError as exc:
        report.add("url", FAIL, str(exc))
        return _finish(report, secrets_seen)
    report.header.append(f"url         {url}   (source: {url_src})")
    report.header.append(f"token file  "
                         f"{token_path if token_path else '<none>'}")

    health_url = f"{origin}/health"
    try:
        t0 = time.monotonic()
        status, _hdrs, body = _http(health_url, None, args.timeout)
        dt = time.monotonic() - t0
        body_s = body.strip().replace("\n", " ")[:120]
        if status == 200:
            report.add("health", OK,
                       f"GET {health_url} -> 200 in {dt:.2f}s  {body_s}")
        else:
            report.add("health", FAIL,
                       f"GET {health_url} -> {status} in {dt:.2f}s  {body_s}")
    except Exception as exc:                                   # noqa: BLE001
        report.add("health", FAIL,
                   f"GET {health_url} failed: {describe_exc(exc)}",
                   ["the deployment did not answer its unauthenticated "
                    "health path — nothing below this line can be trusted"])

    # POST: an outer layer answers a GET 405 before auth, which would not test auth.
    init_body = json.dumps({
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "kbox-mcp-selftest",
                                  "version": "1"}},
    }).encode()
    base_headers = {"Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream"}
    for label, extra, why in (
        ("auth_armed", {},
         "an unauthenticated POST must be refused"),
        ("auth_rejects_bad_token",
         {"Authorization": f"Bearer sk-kbox-{secrets.token_urlsafe(24)}"},
         "a well-formed but unknown token must be refused"),
    ):
        try:
            status, hdrs, _body = _http(url, dict(base_headers, **extra),
                                        args.timeout, method="POST",
                                        body=init_body)
        except Exception as exc:                               # noqa: BLE001
            report.add(label, UNMEASURABLE,
                       f"control could not run: {describe_exc(exc)}")
            continue
        challenge = header_value(hdrs, "WWW-Authenticate")
        if status == 401:
            report.add(label, OK,
                       f"POST {url} -> 401 "
                       f"{challenge or '(no challenge header)'}", [why])
        else:
            report.add(label, FAIL,
                       f"POST {url} -> {status}, expected 401",
                       [why, "an auth gate that does not refuse is not a gate"])

    if not agents:
        report.add("handshake", UNMEASURABLE,
                   "no credential to present — the authenticated half of the "
                   "boundary was not exercised")
        return _finish(report, secrets_seen)

    probes: list[AgentProbe] = [asyncio.run(_probe_agent(
        url, agent, timeout=args.timeout, gate_tool=args.gate_tool)) for agent in agents]

    live = [p for p in probes if p.error is None]
    hs_detail = []
    for probe in probes:
        if probe.error:
            # The transport's message names no cause: ask again over plain HTTP,
            # to tell a credential (401) from an endpoint (404/5xx).
            code = ""
            try:
                status, _h, _b = _http(
                    url, dict(base_headers,
                              Authorization=f"Bearer {probe.agent.token}"),
                    args.timeout, method="POST", body=init_body)
                code = f"  [HTTP {status} for this credential]"
            except Exception:                                  # noqa: BLE001
                pass
            hs_detail.append(f"{probe.agent.name}: FAILED — "
                             f"{probe.error}{code}")
        else:
            hs_detail.append(
                f"{probe.agent.name}: {probe.server or '<no server info>'} "
                f"in {probe.handshake_s:.2f}s")
    report.add("handshake",
               OK if len(live) == len(probes) else FAIL,
               f"{len(live)}/{len(probes)} agent(s) completed the MCP "
               f"handshake", hs_detail)

    if not live:
        return _finish(report, secrets_seen)

    sets = {p.agent.name: (p.tools or set()) for p in live}
    empty = sorted(n for n, s in sets.items() if not s)
    union: set[str] = set().union(*sets.values()) if sets else set()
    detail = [f"{name}: {len(tools)} tools" for name, tools in sorted(sets.items())]
    first = next(iter(sets.values()))
    all_same = all(s == first for s in sets.values())
    if all_same and len(sets) > 1:
        detail.append("all agents see the SAME set — tools/list is not "
                      "tier-filtered on this deployment; per-tool gating is "
                      "enforced at call time, so a tool being LISTED says "
                      "nothing about whether you may call it")
    elif not all_same:
        for name, tools in sorted(sets.items()):
            detail.append(f"{name} only: {sorted(tools - set.intersection(*sets.values()))}")
    report.add("tools_list", FAIL if empty else OK,
               (f"{len(union)} distinct tool(s) offered"
                if not empty else
                f"agents with an empty tool list: {empty}"),
               detail)

    local = local_tool_names(getattr(args, "local_server", None))
    ack, ack_problems = load_ack(ACK_PATH)
    parity = classify_tool_parity(local, union, ack)
    detail = [f"local registry: {len(local)} tool(s) "
              f"(live FastMCP registry, discovered not declared)",
              f"deployed:       {len(union)} tool(s)"]
    if not local:
        detail.append("LOCAL REGISTRY IS EMPTY — the comparison would pass "
                      "vacuously, so it fails instead")
    if parity["unacked"]:
        detail.append(f"local-only, UNACKNOWLEDGED: {parity['unacked']}")
        detail.append("this tree registers these; the deployment does not "
                      "offer them, so a caller here fails only at use")
    for tool in parity["acked"]:
        detail.append(f"local-only, KNOWN: {tool} — "
                      f"{ack[tool].get('reason')}")
    if parity["stale_ack"]:
        detail.append(f"STALE acknowledgement: {parity['stale_ack']} — "
                      f"acknowledged as absent, but present")
    if parity["deployed_only"]:
        detail.append(f"deployed-only (deployment ahead of this tree, no "
                      f"local caller breaks): {parity['deployed_only']}")
    for prob in ack_problems:
        detail.append(f"PROBLEM: {prob}")
    outcome = FAIL if ack_problems else parity["outcome"]
    report.add("tool_parity", outcome,
               ("local and deployed tool sets agree"
                if outcome == OK and not parity["local_only"]
                else f"local-only: {parity['local_only'] or 'none'}  "
                     f"deployed-only: {parity['deployed_only'] or 'none'}"),
               detail)

    tier_outcomes, tier_detail = [], []
    for probe in live:
        outcome, sentence = classify_tier(
            probe.agent.claimed_tier, probe.reported_tier, probe.observed_tier)
        tier_outcomes.append(outcome)
        tier_detail.append(f"{probe.agent.name}: [{outcome}] {sentence}")
        if probe.gate_note:
            tier_detail.append(f"{probe.agent.name}: {probe.gate_note}")
    refused = [p.agent.name for p in live
               if p.observed_tier not in (None, "admin")]
    accepted = [p.agent.name for p in live if p.observed_tier == "admin"]
    tier_detail.append(
        f"gate probe: {args.gate_tool}(include_all=true) — read-only, no GPU, "
        f"no mutation")
    if not refused:
        tier_outcomes.append(UNMEASURABLE)
        tier_detail.append(
            "NO agent was refused by the admin gate, so the gate was never "
            "exercised — a gate nobody has watched refuse is not shown to "
            "refuse. Present a non-admin token to close this.")
    else:
        tier_detail.append(
            f"gate refused: {refused}   gate accepted: {accepted or 'none'} "
            f"— the refusal is the control that makes the acceptance mean "
            f"something")
    report.add("tier_observed", aggregate(tier_outcomes),
               f"{len(live)} agent(s) probed by behaviour, not by file label",
               tier_detail)

    return _finish(report, secrets_seen)


def _finish(report: Report, secrets_seen) -> Report:
    """The last gate: scan the rendered report itself for every secret."""
    hits = redaction_violations(report.render(), secrets_seen)
    if hits:
        report.checks.append(Check(
            "redaction", FAIL,
            f"the assembled report contains {len(hits)} token value(s) "
            f"(fp: {sorted(hits)}) — refusing to print it",
            ["this is a defect in the probe, not in the boundary"]))
        report.checks = [c for c in report.checks if c.name == "redaction"]
        report.header = []
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kbox mcp --selftest",
        description="Client-side health probe of the MCP/Modal boundary.")
    parser.add_argument("--url", default=None,
                        help="MCP endpoint (default: KBOX_MCP_URL, then the "
                             "shared client default)")
    parser.add_argument("--token-file", default=None,
                        help="token JSON (default: KBOX_MCP_TOKEN_FILE, then "
                             "~/.config/kernelbox-mcp/tokens.json)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="per-request deadline in seconds (default: 60)")
    parser.add_argument("--gate-tool", default="artifact_list",
                        help="admin-gated, side-effect-free tool used to "
                             "observe tier (default: artifact_list)")
    parser.add_argument("--json", action="store_true",
                        help="emit the report as JSON")
    return parser


def _quiet_transport_logs() -> None:
    # A verdict buried in transport chatter gets skimmed.
    import logging
    logging.getLogger().setLevel(logging.WARNING)
    for name in ("httpx", "httpx2", "httpcore", "mcp", "anyio"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv or []))
    args.local_server = None
    _quiet_transport_logs()
    report = run_probe(args)
    if args.json:
        print(json.dumps(report.as_json(), indent=2))
    else:
        print(report.render())
    return exit_code_for(report.verdict)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
