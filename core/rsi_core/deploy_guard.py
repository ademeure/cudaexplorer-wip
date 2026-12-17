"""The two rules every Modal deploy entry point keeps (docs/modal/STUDIO.md, "Deploy guards").
Rule A: name the environment (--env, or MODAL_ENVIRONMENT; main only by --env main), never Modal's
default, which once redeployed the live app in main 19 times. Rule B: a checkout with tracked
changes refuses unless --allow-dirty; the release records do not count.

It also holds what every deploy that keeps a web address needs: the one check of an address suffix
(is_label_suffix), the host Modal gives a labelled web endpoint (modal_host, modal_source,
host_keeps_label), the rule for an app Modal shows stopped (stopped_refusal), the deploy a modal CLI run is
making (modal_deploy_target, modal_deploy_ref) and the one way each of the two web apps deploys
(unsupported_deploy): a raw `modal deploy` of the studio's app.py, or one it reads as giving an app the
router's name, refuses before any other check.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Mapping, MutableMapping, Optional, Sequence

#: the owner's production environment (Modal's default environment name)
PRODUCTION = "main"
ENV_VAR = "MODAL_ENVIRONMENT"


class Refused(Exception):
    """A guard's refusal; ``str()`` is the message to print."""


def environment(cli_env: Optional[str], environ: Optional[Mapping[str, str]] = None, *,
                flag: str = "--env") -> str:
    """The environment a deploy targets (rule A), or Refused. The command line wins over
    MODAL_ENVIRONMENT."""
    environ = os.environ if environ is None else environ
    var = (environ.get(ENV_VAR) or "").strip()
    if cli_env is not None:
        cli = cli_env.strip()
        if not cli:
            raise Refused(f"{flag} is empty: name the Modal environment to deploy to")
        return cli
    if not var:
        raise Refused(f"no Modal environment named: pass {flag} <env> (or set {ENV_VAR}). "
                      "Modal's own default (the profile's environment, else the "
                      f"workspace's `{PRODUCTION}`, production) is never used")
    if var == PRODUCTION:
        raise Refused(f"{ENV_VAR}={PRODUCTION} alone does not deploy to `{PRODUCTION}` "
                      f"(production): pass {flag} {PRODUCTION} on the command line")
    return var


def select(env: str, environ: Optional[MutableMapping[str, str]] = None) -> str:
    """Point every Modal lookup of this process at ``env`` (as ``modal deploy -e`` does: Modal
    reads ``MODAL_ENVIRONMENT`` before its profile) and return it."""
    (os.environ if environ is None else environ)[ENV_VAR] = env
    return env


#: a web address suffix (studio/cloud/deploy.py init, bootstrap.py) is exactly this many lowercase hex
#: digits, so a label <app>-<suffix> cannot be guessed from the app's name
LABEL_SUFFIX_HEX = 10
#: the longest first label Modal keeps whole, and how it shortens a longer one (modal_host)
MODAL_LABEL_MAX = 63
_MODAL_KEPT = 56
_MODAL_HASH = 6


def is_label_suffix(value) -> bool:
    """``value`` is a web address suffix: a str of exactly LABEL_SUFFIX_HEX lowercase hex digits. An empty
    string, a JSON false, 0 or a list is not one, so a caller never reads it as "no suffix"."""
    return (isinstance(value, str) and len(value) == LABEL_SUFFIX_HEX
            and all(c in "0123456789abcdef" for c in value))


def modal_first_label(source: str, label: str) -> str:
    """The first DNS label of the host Modal gives the web endpoint labelled ``label`` in ``source``, which
    is the workspace's name, then "-<web suffix>" in every environment whose web suffix is not empty (an
    environment's web suffix is its name unless its owner changed it). It is ``<source>--<label>``,
    shortened by the rule Modal's guide states (https://modal.com/docs/guide/webhook-urls, "Truncation"):
    "If a generated subdomain label is longer than 63 characters, it will be truncated." "The truncation
    happens by calculating a SHA-256 hash of the overlong label, then taking the first 6 characters of this
    hash." "The overlong subdomain label is truncated to 56 characters, and then joined by a dash to the
    hash prefix." The same page's example keeps 39 characters before its hash, so the guide does not
    settle the rule alone: every check built on this refuses when Modal's address differs from it, rather
    than guess (docs/modal/STUDIO.md, "Web addresses")."""
    first = f"{source}--{label}".lower()
    if len(first) > MODAL_LABEL_MAX:
        digest = hashlib.sha256(first.encode()).hexdigest()
        first = first[:_MODAL_KEPT] + "-" + digest[:_MODAL_HASH]
    return first


def modal_host(source: str, label: str, region: str = "") -> str:
    """The host Modal gives the web endpoint labelled ``label`` in ``source`` (modal_first_label):
    ``<first>.modal.run``, or ``<first>.<region>.modal.run`` where Modal serves it in a region."""
    return modal_first_label(source, label) + (f".{region}" if region else "") + ".modal.run"


def modal_host_parts(host: str) -> Optional[tuple]:
    """``(first label, region)`` of a Modal web host, ``<first>.modal.run`` (region "") or
    ``<first>.<region>.modal.run``, or None for any other host (a custom domain, a proxy)."""
    first, _, rest = host.lower().rstrip(".").partition(".")
    if not first:
        return None
    if rest == "modal.run":
        return first, ""
    region = rest[:-len(".modal.run")] if rest.endswith(".modal.run") else ""
    if region and all(c.isalnum() or c == "-" for c in region):     # one DNS label: no dot
        return first, region
    return None


def _shortened(first: str) -> bool:
    """``first`` has the shape of a shortened first label: 56 characters, a dash and 6 hex digits."""
    return (len(first) == MODAL_LABEL_MAX and first[_MODAL_KEPT] == "-"
            and all(c in "0123456789abcdef" for c in first[_MODAL_KEPT + 1:]))


def modal_source(host: str, label: str, known: str = "") -> Optional[str]:
    """The source (as modal_host takes it) whose web endpoint labelled ``label`` Modal serves at ``host``,
    in any region, read from the host itself; None when ``host`` is not that endpoint's (another label,
    another domain) or holds too little of its source to tell: a shortened host keeps only the first 56
    characters, so a source of 56 characters fills them and a longer one cannot be read from it at all.
    ``known`` is a source the deploy found (modal_web_source), taken only when it gives ``host`` exactly."""
    parts = modal_host_parts(host)
    if parts is None:
        return None
    first = parts[0]
    ends = [i for i in range(1, len(first) - 1) if first.startswith("--", i)]
    if _shortened(first):
        ends.append(_MODAL_KEPT)                    # the kept part is the whole source
    for end in ends:
        if modal_first_label(first[:end], label) == first:
            return first[:end]
    if known and modal_first_label(known, label) == first:
        return known.lower()
    return None


def host_keeps_label(host: str, label: str, source=None) -> bool:
    """Whether Modal's web host ``host`` (in any region) is the endpoint labelled ``label``, compared
    exactly: read from the host itself (modal_source), else, for a shortened host whose source it does not
    hold, against ``source()``, the source Modal's own names give (modal_web_source), which may raise
    Refused. Without ``source`` such a host is not taken as kept."""
    parts = modal_host_parts(host)
    if parts is None:
        return False
    if modal_source(host, label) is not None:
        return True
    return source is not None and _shortened(parts[0]) and modal_first_label(source(), label) == parts[0]


def stopped_refusal(what: str, named: str, held, fix: str) -> Optional[str]:
    """The one rule for an app Modal shows stopped, every deploy entry point's: Modal names no address for
    it, so a deploy keeps the suffix a record holds. ``held`` is that suffix, "" where Modal's own state
    shows the app has none, or None where nothing holds one; ``named`` is the deploy's ("" for none). Words
    for the refusal when they differ or nothing holds one, else None."""
    if held is None:
        return (f"{what} is stopped, so Modal names no address to check this deploy against, and no record "
                f"holds its address suffix: {fix}")
    if named != held:
        return (f"{what} is stopped, and it comes back at the address "
                + (f"its suffix {held} gives" if held else "with no suffix")
                + ", but this deploy names " + (f"the suffix {named}" if named else "none")
                + f", so it would move that address: {fix}")
    return None


#: the states Modal's app list gives an app that `modal run` or `modal serve` started (modal_proto's AppState,
#: lowercased): no deployment, so such an entry holds no web address a deploy could move, and the deploys'
#: reads of the app list leave it out
EPHEMERAL_APP_STATES = frozenset(("ephemeral", "detached", "detached_disconnected"))


def suffix_in_host(host: str, label: str) -> Optional[str]:
    """The suffix of the web endpoint Modal serves at ``host`` when its label is ``label`` or
    ``<label>-<suffix>``: "" for ``label`` itself, else the suffix, or None when neither can be read from
    ``host``. A shortened host ends in a hash, so its suffix can be read only by knowing it already. The
    label is lowercased, as modal_first_label builds the host."""
    if modal_source(host, label) is not None:
        return ""
    parts = modal_host_parts(host)
    if parts is None:
        return None
    source, sep, suffix = parts[0].rpartition(f"--{label.lower()}-")
    if sep and source and is_label_suffix(suffix) and modal_first_label(source, f"{label}-{suffix}") == parts[0]:
        return suffix
    return None


def modal_web_source(modal, env: str) -> str:
    """The source of every web host in the Modal environment ``env``, from Modal's own names: the
    workspace's name, then "-<web suffix>" unless the environment's web suffix is empty. ``modal`` is the
    caller's imported modal package (rsi_core imports none), with modal.environments loaded. Refused when
    Modal does not say."""
    try:
        workspace = modal.Workspace.from_context()
        workspace.hydrate()
        name = workspace.name
        suffix = next((e.webhook_suffix for e in modal.environments.list_environments() if e.name == env), None)
    except Exception as exc:                        # noqa: BLE001 - said in the refusal
        raise Refused(f"Modal did not give the workspace's name and the environment {env}'s web suffix "
                      f"({type(exc).__name__}: {str(exc)[:200]})") from None
    if not name or suffix is None:
        raise Refused(f"Modal did not give the workspace's name and the environment {env}'s web suffix")
    return f"{name}-{suffix}" if suffix else name


def _is_modal_cli(prog: str) -> bool:
    p = prog.replace("\\", "/")
    return os.path.basename(p) in ("modal", "modal.exe") or p.endswith("/modal/__main__.py")


#: the modal CLI's options that take a value (``modal --help``, ``modal deploy
#: --help``): their value is never the command, an app or an ``-e``
_MODAL_VALUE_OPTIONS = frozenset(("--profile", "--name", "--tag", "--strategy", "-e", "--env"))
#: and those that take none
_MODAL_FLAGS = frozenset(("-m", "--stream-logs", "--no-stream-logs", "--timestamps", "--help", "--version"))


def _modal_words(args: Sequence[str]) -> dict:
    """The modal CLI's words after the program: ``command``, the first word that is neither an option nor
    an option's value (``modal --profile NAME deploy``), ``ref``, the next such word (the app a deploy
    imports), the last ``-e``/``--env`` and ``--name`` values as the CLI takes them (None without one), and
    ``unread``: each option the guard cannot read exactly, one it does not know or several short options
    joined into one word (``-me``), since what it means could decide the environment or the app. This is
    no copy of the CLI's parser: a deploy holding an unread word refuses (modal_deploy_target). An empty
    ``--name`` is None, because the CLI takes it for none and deploys under the App's own name.
    ``unread_first`` says whether an unread word comes before the command, where it could hide which
    command it is."""
    args = [str(a) for a in args]
    out, i = {"command": None, "ref": None, "env": None, "name": None, "unread": [], "unread_first": False}, 0
    while i < len(args):
        a = args[i]
        if a in _MODAL_VALUE_OPTIONS:
            value = args[i + 1] if i + 1 < len(args) else ""
            if a in ("-e", "--env"):
                out["env"] = value
            elif a == "--name":
                out["name"] = value or None
            i += 2
            continue
        option, eq, value = a.partition("=")
        if a.startswith("--") and eq and option in _MODAL_VALUE_OPTIONS:
            if option == "--env":
                out["env"] = value
            elif option == "--name":
                out["name"] = value or None
        elif a.startswith("-e") and not a.startswith("--") and len(a) > 2:
            out["env"] = a[2:]                      # -eENV: the rest of the word is the value
        elif a.startswith("-"):
            if a not in _MODAL_FLAGS:
                out["unread"].append(a)
                out["unread_first"] = out["unread_first"] or out["command"] is None
        elif out["command"] is None:
            out["command"] = a
        elif out["ref"] is None:
            out["ref"] = a
        i += 1
    return out


def parse_modal_args(args: Sequence[str]) -> tuple:
    """``(command, env)`` of the modal CLI's words after the program (_modal_words)."""
    words = _modal_words(args)
    return words["command"], words["env"]


def is_modal_deploy(argv: Sequence[str]) -> bool:
    """``argv`` is the modal CLI's (``modal ...`` or ``python -m modal ...``) and its command is
    ``deploy``, or may be: a word the guard cannot read before the command could hide which command it is,
    so such a command line that holds the word ``deploy`` counts too. A word it cannot read after another
    command belongs to that command, so ``modal serve -n deploy`` or ``modal run -n deploy`` is no deploy."""
    if not argv or not _is_modal_cli(str(argv[0])):
        return False
    words = _modal_words(argv[1:])
    return words["command"] == "deploy" or (words["unread_first"] and "deploy" in map(str, argv[1:]))


def _deploy_words(argv: Sequence[str]) -> dict:
    """_modal_words of a modal CLI deploy's command line, or Refused for one that holds a word the guard
    cannot read exactly."""
    words = _modal_words(argv[1:])
    if words["unread"]:
        raise Refused(f"this `modal deploy` command line holds {', '.join(map(repr, words['unread']))}, which "
                      "the guard cannot read exactly (an option it does not know, or several short options "
                      "joined into one word), so it cannot tell which environment or app the deploy makes: "
                      "write each option apart, as `modal deploy --help` lists them")
    return words


def modal_deploy_ref(argv: Optional[Sequence[str]] = None) -> Optional[str]:
    """The app a modal CLI deploy run by this process imports, as its command line names it (a file, or a
    module after ``-m``, with ``::<name>`` for one App of several), or None when this process is not one
    or names none. Refused for a command line that holds a word the guard cannot read exactly
    (_modal_words), since that word could change which app the deploy imports."""
    argv = sys.argv if argv is None else argv
    return _deploy_words(argv)["ref"] if is_modal_deploy(argv) else None


def modal_cli_env(argv: Sequence[str]) -> Optional[str]:
    """The ``-e``/``--env`` value on a modal CLI command line (the last one, as the CLI takes it),
    None without one."""
    return parse_modal_args(argv[1:])[1]


def raw_modal_deploy(argv: Optional[Sequence[str]] = None,
                     environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Rule A for an app module modal deploy imports: None outside a local modal deploy. Modal has
    already copied -e into MODAL_ENVIRONMENT, so the command line tells -e main from
    MODAL_ENVIRONMENT=main."""
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    if environ.get("MODAL_IS_REMOTE") == "1" or not is_modal_deploy(argv):
        return None
    return environment(_deploy_words(argv)["env"], environ, flag="-e")


def modal_deploy_target(app: str, argv: Optional[Sequence[str]] = None,
                        environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The environment a modal CLI deploy run by this process puts the app ``app`` in (rule A), or None
    when this process is not one. Unlike raw_modal_deploy it counts a deploy run inside a Modal container,
    as the installer runs its own, because every deploy must keep the live web addresses. Refused when
    ``--name`` names another app: that deploy would give this app's web labels to the other one, and when
    the command line holds a word the guard cannot read exactly (_modal_words)."""
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    if not is_modal_deploy(argv):
        return None
    words = _deploy_words(argv)
    if words["name"] is not None and words["name"] != app:
        raise Refused(f"--name {words['name']!r} is not the app {app!r}, so the deploy would give {app!r}'s web "
                      "addresses to another app: leave --name out (a studio takes its name from KG_STUDIO_APP; "
                      "KernelBox's is fixed)")
    return environment(words["env"], environ, flag="-e")


#: the router's deployment name (kernelbox.modal_shared.APP_NAME). Its one supported deploy, ROUTER_COMMAND,
#: deploys it from its own process (App.deploy) and runs no `modal deploy`, so no `modal deploy` command line
#: may give an app this name
ROUTER_APP = "kernelbox"
ROUTER_COMMAND = "python -m kernelbox.deploy deploy --env <env>"
#: the studio's supported deploy; the installer (studio/cloud/bootstrap.py) is the other one
STUDIO_COMMAND = "python studio/cloud/deploy.py deploy --env <env>"
#: how a supported studio deploy marks the `modal deploy` it starts: its own process id, in that child's
#: environment alone, which the child compares with its parent's (supported_deploy), so a value left in a
#: shell, or copied from another run, names another process and does not count
SUPPORTED_ENV = "KG_SUPPORTED_DEPLOY"


def supported_child_env(environ: Mapping[str, str]) -> dict:
    """``environ`` with the mark of this process, for the `modal deploy` it starts as its direct child."""
    return {**environ, SUPPORTED_ENV: str(os.getpid())}


def supported_deploy(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Whether this process is the direct child of the supported deploy that marked it (supported_child_env)."""
    raw = ((os.environ if environ is None else environ).get(SUPPORTED_ENV) or "").strip()
    return raw.isdigit() and int(raw) == os.getppid()


def unsupported_deploy(studio: bool = False, router: bool = False, argv: Optional[Sequence[str]] = None,
                       environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The one-sentence refusal for a modal CLI deploy run by this process that no supported command started,
    or None, and None outside a modal CLI deploy; each caller asks it before its other checks. A deploy of the
    studio (``studio``, said by app.py, which defines its App) refuses without the supported deploy's mark,
    whatever else its command line holds. One whose deployment name is the router's refuses always:
    ``--name kernelbox`` given to any module, or, with no ``--name`` (an empty one is none), a module that
    publishes an App of that name (``router``, the caller's reading of the app reference and its App's name).
    A ``--name`` is read from the command line as the CLI takes it (_modal_words), and a command line the
    guard cannot read exactly is otherwise Refused."""
    argv = sys.argv if argv is None else argv
    if not is_modal_deploy(argv):
        return None
    if studio and not supported_deploy(environ):
        return (f"refused this raw `modal deploy` of studio/cloud/app.py, so nothing was deployed: run "
                f"`{STUDIO_COMMAND}`")
    name = _deploy_words(argv)["name"]
    if name == ROUTER_APP or (name is None and router):
        return (f"refused this `modal deploy`, whose app would take the name of KernelBox's router, so nothing "
                f"was deployed: run `{ROUTER_COMMAND}`")
    return None


#: how a deploy entry point hands ``--allow-dirty`` to the ``modal deploy`` it
#: runs (studio/cloud/deploy.py); a raw ``modal deploy`` may set it too, loudly
ALLOW_DIRTY_ENV = "KG_DEPLOY_ALLOW_DIRTY"


def refuse_raw_modal_deploy(what: str, root=None, argv: Optional[Sequence[str]] = None,
                            environ: Optional[Mapping[str, str]] = None) -> None:
    """An app module's import-time guard under a local modal deploy: rule A, and rule B when root
    names the checkout (KG_DEPLOY_ALLOW_DIRTY=1 allows dirty)."""
    environ = os.environ if environ is None else environ
    try:
        if raw_modal_deploy(argv, environ) is not None and root is not None:
            clean_tree(root, environ.get(ALLOW_DIRTY_ENV) == "1")
    except Refused as exc:
        raise SystemExit(f"[deploy] refused `modal deploy` of {what}: {exc}. Nothing was "
                         "deployed.") from None



def _git(top: Path, *args: str, stdin: Optional[str] = None) -> str:
    # Without GIT_*: an inherited GIT_DIR, GIT_WORK_TREE or GIT_INDEX_FILE (a git hook sets them)
    # would make git answer for another checkout than top.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        r = subprocess.run(["git", "-C", str(top), *args], capture_output=True, text=True,
                           input=stdin, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Refused(f"cannot read the checkout {top} ({type(exc).__name__}: {exc})") from None
    if r.returncode != 0:
        raise Refused(f"cannot read the checkout {top} (git {args[0]}: rc {r.returncode}, "
                      f"{r.stderr.strip()[-300:]})")
    return r.stdout


def _blob_sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _hidden_changes(top: Path) -> List[str]:
    """Index-flagged tracked files whose kind, exec bit or bytes changed; absent sparse skip-
    worktree files do not count."""
    flagged = []
    for ent in _git(top, "ls-files", "-v", "-z").split("\0"):
        if len(ent) > 2 and (ent[0].islower() or ent[0] == "S"):
            flagged.append((ent[0], ent[2:]))
    if not flagged:
        return []
    staged = {}
    for ent in _git(top, "ls-files", "-s", "-z", "--", *[p for _, p in flagged]).split("\0"):
        if "\t" in ent:
            meta, path = ent.split("\t", 1)
            mode, sha = meta.split()[:2]
            staged[path] = (mode, sha)
    out, to_hash = [], []
    for tag, path in flagged:
        full = top / path
        mode, sha = staged.get(path, ("", ""))
        why = None
        if not os.path.lexists(full):
            if tag.islower() and tag != "s":         # assume-unchanged, not skip-worktree
                why = "deleted"
        elif mode == "120000":
            if not full.is_symlink():
                why = "no longer a symlink"
            elif _blob_sha(os.fsencode(os.readlink(full))) != sha:
                why = "another symlink target"
        elif full.is_symlink() or not full.is_file():
            why = "no longer a regular file"
        elif (mode == "100755") != bool(os.stat(full).st_mode & 0o100):
            why = "another executable bit"
        else:
            to_hash.append((path, sha))
        if why:
            out.append(f" H {path} ({why}; hidden from git status by an index flag)")
    if to_hash:
        have = _git(top, "hash-object", "--stdin-paths",
                    stdin="\n".join(p for p, _ in to_hash) + "\n").split()
        out += [f" H {p} (hidden from git status by an index flag)"
                for (p, sha), h in zip(to_hash, have) if h != sha]
    return out


def tracked_changes(root) -> Optional[List[str]]:
    """``git status --porcelain`` lines of root's tracked changes, plus those an index flag hides;
    None when root holds no .git (a .git further up never counts)."""
    top = Path(os.path.realpath(os.path.expanduser(str(root))))
    if not (top / ".git").exists():
        return None
    # The release's own records are not code (rsi_core.release_records), matched by exact path on
    # each status line: a pathspec would also hide files under a directory named like a record.
    from rsi_core.release_records import is_release_record
    out = _git(top, "status", "--porcelain", "--untracked-files=no")
    lines = [ln for ln in out.splitlines() if ln.strip()]
    # Only a plain content edit (M) of a record is left out; a type change, add, delete or rename
    # still refuses.
    return [ln for ln in lines
            if not (set(ln[:2]) <= {"M", " "} and is_release_record(ln[3:]))] + _hidden_changes(top)


def clean_tree(root, allow_dirty: bool, stream=None) -> str:
    """Rule B for root: a one-line verdict, or Refused for tracked changes without allow_dirty
    (then printed under an ALLOW-DIRTY banner)."""
    stream = sys.stderr if stream is None else stream
    changes = tracked_changes(root)
    top = os.path.realpath(os.path.expanduser(str(root)))
    if changes is None:
        return (f"{top} is not a git checkout (an installer image or a copy): no tree to "
                "check for changes")
    if not changes:
        return f"the checkout {top} has no tracked changes"
    shown = "\n  ".join(changes[:40]) + (f"\n  ... {len(changes) - 40} more"
                                         if len(changes) > 40 else "")
    if not allow_dirty:
        raise Refused(f"the checkout {top} has {len(changes)} tracked change(s), so the deploy "
                      f"would ship code no commit holds:\n  {shown}\n  Commit or stash them, "
                      "or pass --allow-dirty (said loudly and logged)")
    print(f"[deploy] ALLOW-DIRTY: deploying {top} with {len(changes)} uncommitted tracked "
          f"change(s); no commit holds what ships:\n  {shown}", file=stream, flush=True)
    return f"ALLOW-DIRTY: the checkout {top} has {len(changes)} tracked change(s)"
