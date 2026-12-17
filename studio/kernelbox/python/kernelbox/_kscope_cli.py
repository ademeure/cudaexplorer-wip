"""Where kernelscope's ``lineinfo-split`` CLI is, for the verbs that run it (inline SASS,
--plan-file, ktime, sass-trace), without importing torch."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys


class InlineSassError(RuntimeError):
    """The inline-SASS pre-step refused or could not run; always fatal for that build. ``code``:
    ``refused``, ``unavailable`` or ``broken`` (the CLI broke its contract); ``report`` is its
    ``--json`` report when written."""

    def __init__(self, message, *, code="refused", report=None):
        super().__init__(message)
        self.code = code
        self.report = report


def inline_sass_cli():
    """``(argv, env, how)`` for ``lineinfo-split``: ``KSCOPE_INLINE_SASS_CLI`` (shell-split),
    then ``KSCOPE_SRC`` (kernelscope's ``src/``), the console script on PATH, then the monorepo
    sibling. ``KSCOPE_SRC`` and the sibling run as ``-m lineinfo_split.cli`` with their ``src/``
    on PYTHONPATH. A set override that does not hold the CLI is refused, never passed over (root
    AGENTS.md cross-unit rule 2). Never a user-specific path; ``InlineSassError('unavailable')``
    names the overrides."""
    override = os.environ.get("KSCOPE_INLINE_SASS_CLI", "").strip()
    if override:
        argv = shlex.split(override)
        if not argv:
            raise InlineSassError(
                "KSCOPE_INLINE_SASS_CLI is set but holds no command",
                code="unavailable")
        exe = argv[0]
        if not os.path.isfile(exe) and shutil.which(exe) is None:
            raise InlineSassError(
                f"KSCOPE_INLINE_SASS_CLI={override!r}: {exe!r} is neither a "
                "file nor a program on PATH",
                code="unavailable")
        return argv, {}, "KSCOPE_INLINE_SASS_CLI"

    # an explicit KSCOPE_SRC wins over the console script on PATH, which may come from another
    # checkout (unit_root below takes it, or refuses it when it does not hold the CLI)
    src_override = bool(os.environ.get("KSCOPE_SRC", "").strip())
    if not src_override:
        found = shutil.which("lineinfo-split")
        if found:
            return [found], {}, "PATH"

    from rsi_core.paths import Unresolved, child_pythonpath, unit_root
    try:
        src_dir = unit_root("kernelscope-src", require=("lineinfo_split/cli.py",))
    except Unresolved as exc:
        if src_override:
            raise InlineSassError(str(exc), code="unavailable") from None
        raise InlineSassError(
            "inline SASS needs the kernelscope `lineinfo-split` CLI and it was "
            "not found: KSCOPE_INLINE_SASS_CLI and KSCOPE_SRC are unset, "
            "`lineinfo-split` is not on PATH, and the monorepo walk found no "
            f"kernelscope checkout ({exc}). Install it (`uv pip install -e "
            "studio/kernelscope -e core`), set KSCOPE_INLINE_SASS_CLI to the "
            "command, or set KSCOPE_SRC to kernelscope's src/ directory.",
            code="unavailable") from None

    # kernelscope's src first, then the kerneltools this process imports (the library both
    # apps share), so the CLI child runs the same library code as its parent
    rest = child_pythonpath(("kerneltools",), os.environ.get("PYTHONPATH", ""))
    env = {"PYTHONPATH": (src_dir + os.pathsep + rest) if rest else src_dir}
    how = (f"KSCOPE_SRC {src_dir}" if src_override
           else f"monorepo sibling {os.path.dirname(src_dir)}")
    return [sys.executable, "-m", "lineinfo_split.cli"], env, how


def cli_env(env_extra=None, extra_env=None) -> dict:
    """Merge ``os.environ`` with CLI resolution env and caller overrides."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    if extra_env:
        env.update(extra_env)
    return env


def run_kscope_cli(args=(), *, resolved=None, raw_cmd=None, extra_env=None,
                   timeout_s=None, cwd=None, runner=None, parse_json=False):
    """Resolve ``lineinfo-split`` (or use ``resolved`` / ``raw_cmd``), merge env, and run it.

    Returns ``CompletedProcess``, or parsed JSON from stdout when ``parse_json=True``.
    """
    argv, env_extra, how = inline_sass_cli() if resolved is None else resolved
    cmd = list(raw_cmd) if raw_cmd is not None else [*argv, *args]
    env = cli_env(env_extra, extra_env)
    if runner is None:
        kw = {"cwd": cwd} if cwd is not None else {}
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env=env, timeout=timeout_s, **kw)
    else:
        proc = runner(cmd, env=env, timeout=timeout_s)
    if not parse_json:
        return proc
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        verb = args[0] if args else os.path.basename(cmd[0])
        raise InlineSassError(
            f"{verb} ({how}) wrote no valid JSON: {exc}\n{(proc.stdout or '')[-1500:]}",
            code="broken") from exc
