"""``kbox mcp``: the server's command line, one flag per ``settings.FIELDS`` row
that names one. Flags default to SUPPRESS, so the namespace holds exactly what
was given: flags beat the environment, which beats the table and Mode C."""
from __future__ import annotations

from types import MappingProxyType

import argparse
import logging
import secrets
import sys
from pathlib import Path

from rsi_core import serve_mode

from kernelbox.mcp import auth
from kernelbox.mcp.settings import FIELDS, Settings

log = logging.getLogger("kbox.mcp")

#: One local operator: a wider budget than a shared server's.
MODE_C_QOS = MappingProxyType({"rpm": 60, "burst": 10, "storage_rpm": 1200,
                               "storage_burst": 200, "gpu_concurrency": 4,
                               "max_queue": 32, "gpu_per_agent_cap": 4})


def generate_token() -> str:
    return f"sk-kbox-{secrets.token_urlsafe(32)}"


def version_line() -> str:
    from importlib import metadata
    from kernelbox.mcp import state
    try:
        version = metadata.version("kernelbox")
    except metadata.PackageNotFoundError:
        version = "unknown"
    code = state._code_version_at_start()
    commit = (code["commit"] or "unknown")[:10]
    return f"kbox mcp {version} (commit {commit}{', dirty' if code['dirty'] else ''})"


class _RemovedFlag(argparse.Action):
    """A flag of the removed ephemeral server mode: it refuses by name, because going on without it
    would keep data for someone who asked this server to keep none."""

    def __init__(self, option_strings, dest, **kw):
        super().__init__(option_strings, dest=argparse.SUPPRESS,
                         default=argparse.SUPPRESS, nargs=0, **kw)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error(f"{option_string} is refused: KernelBox's ephemeral server mode was removed. "
                     "kbox mcp --storeless is the KernelBox that keeps no store")


class _RefusedTokenFlag(argparse.Action):
    """``--token``, removed because a secret on the command line shows in every process listing
   . It takes its value, in both ``--token VALUE`` and ``--token=VALUE``, so argparse never
    echoes it back as an unrecognized argument, and it refuses by name without the value."""

    def __init__(self, option_strings, dest, **kw):
        super().__init__(option_strings, dest=argparse.SUPPRESS,
                         default=argparse.SUPPRESS, nargs="?", **kw)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.error("--token is refused: a token on the command line shows in every process "
                     "listing. Put the tokens in a 0600 JSON file and pass --tokens-file PATH "
                     "(or set KBOX_MCP_TOKENS_JSON)")


class _VersionAction(argparse.Action):
    """Built only when asked: the line runs git."""

    def __init__(self, option_strings, dest, **kw):
        super().__init__(option_strings, dest=argparse.SUPPRESS,
                         default=argparse.SUPPRESS, nargs=0, **kw)

    def __call__(self, parser, namespace, values, option_string=None):
        print(version_line())
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kbox mcp",
        description="KernelBox MCP server for AI-assisted kernel development",
        allow_abbrev=False)
    parser.add_argument("--version", action=_VersionAction,
                        help="print the package version and commit, and exit")
    parser.add_argument("--ephemeral", "--unhardened-host", action=_RemovedFlag,
                        help=argparse.SUPPRESS)
    parser.add_argument("--token", action=_RefusedTokenFlag, help=argparse.SUPPRESS)
    groups: dict[str, argparse._ArgumentGroup] = {}
    for field in FIELDS:
        if not field.flags:
            continue
        target = parser
        if field.group is not None:
            if field.group not in groups:
                groups[field.group] = parser.add_argument_group(field.group)
            target = groups[field.group]
        target.add_argument(*field.flags, dest=field.name,
                            default=argparse.SUPPRESS, **field.cli)
    return parser


def parse(argv=None, env=None) -> tuple[Settings, frozenset]:
    parser = build_parser()
    given = vars(parser.parse_args(argv))
    return Settings.from_env(env).replace(**given), frozenset(given)


#: The file, in the client config dir (rsi_core.mcp.config_dir), where --mode-c keeps the admin
#: token it generates; a client reads it with KBOX_MCP_TOKEN_FILE.
MODE_C_TOKEN_FILE = "mode-c-token"


def keep_generated_token(token: str, token_dir=None, env=None) -> str:
    """Write a generated token to a 0600 file and return its path. A secret never goes to a log, and
    a server under systemd has its stderr in the journal. The folder is the client config dir
    (``KBOX_MCP_CONFIG_DIR``, read from ``env``) unless ``token_dir`` names one; a folder that others
    can write is refused, because they could swap the file."""
    from rsi_core.secrets import write_secret_file
    from kernelbox.mcp.settings import client_config_dir
    folder = Path(token_dir if token_dir is not None else client_config_dir(env)).expanduser()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.stat().st_mode & 0o022:
        raise OSError(f"{folder} is writable by other users (chmod 700 it)")
    path = folder / MODE_C_TOKEN_FILE
    # 0600 from its creation on, flushed, and the rename synced too: a client reads this secret
    # by path, and the server writes it once at its start
    write_secret_file(path, token + "\n", mode=0o600, mkdir=False, fsync_dir=True)
    return str(path)


def apply_mode_c(s: Settings, explicit: frozenset, env=None, token_dir=None) -> Settings:
    """A local server whose GPU work runs on Modal, with local durable stores. A token it generates
    goes to a 0600 file in ``token_dir`` (default: the client config dir), and only that file's path
    and the token's fingerprint are printed."""
    root = Path(s.local_state_dir or "~/.cache/kernelbox/mcp").expanduser()
    ch: dict = {}
    for name, value in (("transport", "streamable-http"), ("host", "127.0.0.1"),
                        ("gpu_backend", "modal")):
        if name not in explicit:
            ch[name] = value
    for name, sub in (("task_store", "tasks"), ("artifact_store", "artifacts"),
                      ("persistence_store", "state.sqlite3")):
        if name not in explicit and not getattr(s, name):
            ch[name] = str(root / sub)
    if ch.get("transport", s.transport) == "streamable-http":
        ch["stateless_json"] = True
    for name, value in MODE_C_QOS.items():
        if name not in explicit and name not in s.env_set:
            ch[name] = value
    s = s.replace(**ch)
    if (s.transport != "stdio"
            and not (s.token or s.tokens_file or auth.tokens_configured(env))):
        s = s.replace(token=generate_token())
        from rsi_core import mcp as rsi_mcp
        try:
            path = keep_generated_token(s.token, token_dir, env)
        except OSError as e:
            raise SystemExit(
                f"kbox mcp --mode-c: could not keep the generated admin token ({e}). Pass a token "
                f"(--tokens-file or KBOX_MCP_TOKENS_JSON), or point "
                f"{rsi_mcp.CONFIG_DIR_ENV} at a private folder you can write.") from None
        print(f"[kbox_mcp] generated a local admin token for --mode-c "
              f"({rsi_mcp.token_fingerprint(s.token)}); it is in {path}, and a client reads it "
              f"with KBOX_MCP_TOKEN_FILE={path}", file=sys.stderr, flush=True)
    return s


def main(argv=None):
    # --help and --version answer before the server's heavy imports.
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    given = vars(parser.parse_args(argv))
    explicit = frozenset(given)
    try:
        serve_mode.check()      # KG_CPU_ONLY's value, and the removed mode's KG_EPHEMERAL
    except ValueError as exc:
        parser.error(str(exc))
    s = Settings.from_env().replace(**given)

    if s.generate_token:
        print(generate_token())
        raise SystemExit(0)

    if s.selftest:
        # Before any server set-up: no port, no GPU backend, no GPU-second.
        from kernelbox.mcp.selftest import main as selftest_main
        raise SystemExit(selftest_main([
            *(["--url", s.selftest_url] if s.selftest_url else []),
            *(["--token-file", s.selftest_token_file] if s.selftest_token_file else []),
            "--timeout", str(s.selftest_timeout),
            *(["--json"] if s.selftest_json else []),
        ]))

    from kernelbox.mcp import state
    state._setup_logging(level=s.log_level, json_format=s.log_json)
    if s.storeless:
        from kernelbox.mcp import storeless
        why = storeless.flag_refusal(s, explicit)
        if why:
            parser.error(why)
    if s.mode_c:
        s = apply_mode_c(s, explicit)
    if s.storeless:
        # a network transport's token is app.serve's check, for every server
        why = storeless.gpu_refusal(s) or storeless.worker_refusal()
        if why:
            parser.error(why)
        s = storeless.start(s)

    if sys.platform == "darwin" and s.gpu_backend == "local":
        parser.error(
            "macOS has no supported local CUDA path for KernelBox. Use "
            "`--mode-c` or `--gpu-backend modal` so workers run elsewhere.")
    from kernelbox.mcp import app
    app.serve(s)
