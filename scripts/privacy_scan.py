#!/usr/bin/env python3
"""Refuse a tracked file that holds an identifying value: a home folder, a mount path, an e-mail address, a Modal
workspace host, or a word of the local private word file.

    python3 scripts/privacy_scan.py                  # 0 clean, 1 a finding, 2 the word file cannot be read
    python3 scripts/privacy_scan.py --words FILE     # read the private words from FILE instead

It reads each file git tracks, its path and, unless it is binary or third-party material (THIRD_PARTY), its text. A finding prints the file's path, the
kind of value and how many there are, never the value itself, because the output lands in logs.

The generic shapes need no configuration: /home/<name>, /Users/<name> and /mnt/<name> paths, e-mail addresses
(except the placeholder domains of RFC 2606, git remotes, systemd units, ELF symbol versions and the addresses
ALLOWED keeps), Modal hosts, whose first label names a workspace, Modal call and container ids, whole GPU
UUIDs (except made-up ones), and two traces of the private project's process: a fact credited to an AI reviewer
and a private tracker's issue number. The text members of a .tar.xz archive are read too, one at a time within
size limits; an archive that does not unpack or passes a limit is a finding itself.

The names that must not appear (your machines, people, logins and accounts) cannot be listed in a public
repository, so they come from a word file outside Git: .local/private-words by default, which .gitignore keeps out. Each of its lines is
"<kind> <word>", and # starts a comment. The kinds:

    machine       a machine's name: a word in any case, a numbered sibling (name2), or a part of a camelCase name
    host          a machine whose name is also an ordinary word or a GPU's: only where it names a host, at the head
                  of a session name (name-8), after @, //, ssh or scp, or before a port or a path (name:8321)
    person        a person's name as a whole word, in lower case, Capitalised or UPPER case, but never on a line
                  that states a copyright or licence holder
    login         a login, as a whole word exactly as written
    account       a repository, registry or Modal account, as a whole word in lower case, Capitalised or UPPER case

Without the file the scan checks the generic shapes alone and says so. The file must be your own and readable by
you alone (chmod 600), because it lists what the tree must not hold.
"""
from __future__ import annotations

import argparse
import io
import lzma
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import lint_pool

ROOT = Path(__file__).resolve().parents[1]
WORDS_FILE = ROOT / ".local" / "private-words"
WORD_KINDS = ("machine", "host", "person", "login", "account")
IN_PATH = " in the file's path"
IN_ARCHIVE = " in an archive member"

PATTERNS = {
    "home path": re.compile(r"/home/[A-Za-z0-9._-]+"),
    "macOS home path": re.compile(r"/Users/[A-Za-z0-9._-]+"),
    "mount path": re.compile(r"(?<![A-Za-z0-9._-])/mnt/[A-Za-z0-9._-]+"),
    # The look-behind and the bounded runs keep the search linear on long runs of letters, as in binaries.
    "e-mail address": re.compile(
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63})*\.[A-Za-z]{2,24}"),
    # A whole Modal host whose first label is <workspace>--<app>. A host without the "--" names no workspace.
    "Modal host": re.compile(
        r"(?<![A-Za-z0-9.-])[A-Za-z0-9-]{1,63}--[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,4}\.modal\.run"),
    # A Modal object's id: a function call (fc-), container (ta-), app (ap-) and so on, two letters, a dash and a
    # 26-letter ULID. Each names one call or container of the account that made it.
    "Modal object id": re.compile(r"(?<![A-Za-z0-9])(?:fc|ta|ap|fu|im|in|sb)-[0-9A-Z]{26}(?![A-Za-z0-9])"),
    # A whole NVML UUID, which names one physical GPU board.
    "GPU UUID": re.compile(r"\bGPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b"),
    # A fact credited by name to an AI reviewer of the private project, with its review or round, which points into
    # review material no reader has. A comment states the fact alone.
    "reviewer attribution": re.compile(
        r"\b(?:Codex|Opus)(?: at xhigh| xhigh)?(?:,? (?:review|r[0-9]\b|round|finding)|'s (?:review|finding)| P[0-9]:"
        r"| [0-9]{1,2}\)| [A-Z][0-9]{1,2}\b)"
        r"|\b(?:Codex|Opus)\b[^\n()]{0,40}?\b(?:round|review|finding)\b"
        r"|\b(?:Review finding [0-9]|Batch-[0-9] review|[Rr]eview round [0-9]|review of batch [0-9])"
        # a review round named alone: a numbered round of the reviews or with a finding, an ordinal round joined by a
        # hyphen, or a round in words in brackets (a measurement's numbered round in brackets is no review's)
        r"|\b[Rr]ound[ -](?:[0-9]{1,2}|one|two|three|four)\b(?:[ -]review|,? finding|\s*\((?:Codex|Opus)"
        r"| of the reviews?)"
        r"|\b(?:first|second|third|fourth|[0-9](?:st|nd|rd|th))-round\b"
        r"|\((?:in )?round (?:one|two|three|four)\)"),
    # A number of the private issue tracker, a parenthesised #NNNN or "Issue NNNN:", which points nowhere for a reader.
    "tracker number": re.compile(r"\(#[1-9][0-9]{3,4}(?=[,;)]| step )|\bIssue [1-9][0-9]{3,4}:"),
}
# The kinds that are folders, which a file's own path is not checked for: a folder named home or Users is no leak.
FOLDER_KINDS = ("home path", "macOS home path", "mount path")

# Matches that are placeholders or formats rather than values, by kind.
PLACEHOLDERS = {
    "home path": re.compile(r"^/home/(?:user|you|me|someone|runner|ubuntu|[A-Z_]+)$"),
    "macOS home path": re.compile(r"^/Users/(?:user|you|me|someone|runner|Shared|[A-Z_]+)$"),
    "mount path": re.compile(r"^/mnt/(?:data|disk|scratch|[A-Z_]+)$"),
    "e-mail address": re.compile(
        r"@(?:[A-Za-z0-9-]+\.)*(?:example|invalid|test|localhost|service)$"
        r"|@(?:[A-Za-z0-9-]+\.)*example\.(?:com|net|org)$"
        r"|@lib[A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)*\.so$"
        # a kernel's saved plan file, <function>@<plan>.toml (toml is no top-level domain)
        r"|@[A-Za-z0-9_-]+\.toml$"
        r"|^git@(?:github|gitlab)\.com$"
        r"|^noreply@anthropic\.com$"
        r"|^[0-9]+\+[A-Za-z0-9-]+@users\.noreply\.github\.com$", re.IGNORECASE),
    "Modal host": re.compile(r"^(?:example|me|your-workspace|WORKSPACE)(?:-[0-9]+)?--", re.IGNORECASE),
    # a made-up board: the three middle groups all 0000 or 1234
    "GPU UUID": re.compile(r"^GPU-[0-9a-fA-F]{8}(?:-(?:0000|1234)){3}-"),
}

# Third-party files, whose upstream authors' public contacts stay as their licences and manifests state them.
THIRD_PARTY = re.compile(r"licenses/.+|.+/vendor/.+|.+/notices\.txt|.+/h5web_bundle/.+")

# Public addresses that may stay, by file: {path: {kind: count}}. Give each entry its reason in a comment.
ALLOWED: dict[str, dict[str, int]] = {
    # test vectors of the preview scrubber: made-up addresses it must find inside base64 and hex
    "studio/cloud/preview_build.py": {"e-mail address": 2},
    # a versioned record name (ktime_plan@1) followed by a field, which has an address's shape
    "studio/kernelscope/src/lineinfo_split/ktime/driver/records.py": {"e-mail address": 1},
    "studio/kernelscope/src/lineinfo_split/ktime/regcount.py": {"e-mail address": 1},
    # Claude Code's include syntax (@AGENTS.md) after a JavaScript escape
    "studio/kernelscope/webui/pairfolder.js": {"e-mail address": 1},
    # the plugin's controls write test files as strings, where a newline escape before a pytest mark has an
    # address's shape
    "extra-tests/testing/test_rsi_pytest.py": {"e-mail address": 47},
    "scripts/tree_scan_lint.py": {"e-mail address": 4},
    # the folder named home inside a starting kernel's bake, which the page describes
    "studio/kernelscope/docs/TUTORIAL_BUNDLES.md": {"home path": 1},
    # Tracker numbers, a reviewer credit and a private repository's name left in the classifier's two files, which
    # are hashed into the rules sha its shipped read/write tables are keyed by. Each goes with the next rebuild of
    # those tables.
    "sass-isa/tools/stall/sass_rw.py": {"tracker number": 4, "reviewer attribution": 1},
    "sass-isa/tools/stall/sass_rw_rules.py": {"tracker number": 5, "account name": 1},
    # the Overview pane's H5 save button id, whose camelCase parts can read as a machine word
    "studio/kernelscope/docs/WEBUI_MAP.md": {"machine name": 1},
}

PERSON = "person's name"
# A line that states who holds a copyright or a licence, which names its holder on purpose.
HOLDER_LINE = re.compile(
    r"[ \t]*(?:(?:#|//|/\*|\*)[ \t]*)?(?:Copyright[ \t]+(?:\([cC]\)|©|[0-9]{4})|©|SPDX-FileCopyrightText:)")
URL_USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/@]*$")


def read_words(path: Path) -> dict[str, tuple[str, ...]]:
    """The words of a word file by kind. Raises OSError when it cannot be read, PermissionError when others can read
    it, and ValueError when a line is not "<kind> <word>". No message quotes the file."""
    st = path.stat()
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError(f"{path.name} must be your own file, readable by you alone (chmod 600)")
    words: dict[str, list[str]] = {kind: [] for kind in WORD_KINDS}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        kind, _, word = line.split("#", 1)[0].strip().partition(" ")
        word = word.strip()
        if not kind:
            continue
        if kind not in words or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", word):
            raise ValueError(f"{path.name}:{n}: not '<kind> <word>' with one of the kinds {', '.join(WORD_KINDS)}")
        words[kind].append(word)
    return {kind: tuple(found) for kind, found in words.items()}


def _alternation(words, forms) -> str:
    """Each word in each of forms, escaped, longest first."""
    found = {form(word) for word in words for form in forms}
    return "|".join(re.escape(word) for word in sorted(found, key=len, reverse=True))


def _whole_words(words, forms=(str, str.lower, str.capitalize, str.upper)) -> re.Pattern:
    """Each word in each form as a whole word: no letter, digit or _ on either side."""
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{_alternation(words, forms)})(?![A-Za-z0-9_])")


def patterns_for(words: dict[str, tuple[str, ...]]) -> dict[str, re.Pattern]:
    """The scan's patterns by kind: the generic shapes, then one for each kind of private word the file lists."""
    patterns = dict(PATTERNS)
    if words.get("machine"):
        longest_first = sorted(words["machine"], key=len, reverse=True)
        patterns["machine name"] = re.compile(
            r"(?:(?<![A-Za-z0-9])(?i:" + "|".join(map(re.escape, longest_first)) + r")"
            r"|(?<=[a-z0-9])(?:" + "|".join(re.escape(name.capitalize()) for name in longest_first) + r"))(?![a-z])")
    if words.get("host"):
        name = _alternation(words["host"], (str, str.lower, str.capitalize, str.upper))
        patterns["machine named as a host"] = re.compile("|".join([
            rf"(?<![A-Za-z0-9_.-])(?:{name})-[0-9]+(?![0-9A-Za-z])",
            rf"(?:@|//|\bssh\s+|\bscp\s+)(?:{name})(?![A-Za-z0-9_])",
            rf"(?<![A-Za-z0-9_.-])(?:{name}):[0-9/]"]))
    if words.get("person"):
        patterns[PERSON] = _whole_words(words["person"])
    if words.get("login"):
        patterns["login name"] = _whole_words(words["login"], forms=(str,))
    if words.get("account"):
        patterns["account name"] = _whole_words(words["account"])
    return patterns


def _is_format(text: str, match: re.Match, kind: str) -> bool:
    """Whether a match is a placeholder or a format rather than a value."""
    if kind == PERSON:
        return HOLDER_LINE.match(text, text.rfind("\n", 0, match.start()) + 1) is not None
    if kind == "e-mail address":
        before = text[max(0, match.start() - 256):match.start()]
        # a URL's userinfo, or an scp-style git remote (user@host:org/repo.git)
        if URL_USERINFO.search(before) or re.match(r":[^\s:]", text[match.end():match.end() + 2]):
            return True
    placeholder = PLACEHOLDERS.get(kind)
    return placeholder is not None and bool(placeholder.search(match.group()))


def hits(text: str, patterns: dict[str, re.Pattern], allow: dict[str, int] | None = None) -> dict[str, int]:
    """{kind: count} of the values in text beyond what allow keeps."""
    counts = {}
    for kind, pattern in patterns.items():
        n = sum(1 for m in pattern.finditer(text) if not _is_format(text, m, kind)) - (allow or {}).get(kind, 0)
        if n > 0:
            counts[kind] = n
    return counts


#: An archive is read within these limits: a member past ARCHIVE_MEMBER_MAX bytes, members past ARCHIVE_TOTAL_MAX
#: bytes in all, or more than ARCHIVE_MEMBERS_MAX entries make it a finding of its own, unread.
ARCHIVE_MEMBER_MAX = 64 << 20
ARCHIVE_TOTAL_MAX = 512 << 20
ARCHIVE_MEMBERS_MAX = 20_000
UNREADABLE = "unreadable archive"
TOO_LARGE = "archive past the scan's size limits"


class ArchiveRefused(Exception):
    """An archive the scan cannot read whole within its limits. Its message is the finding's kind."""


class _XzStreams(io.RawIOBase):
    """The decompressed bytes of every XZ stream ``raw`` holds, one after another, as `xz -d` reads concatenated
    streams (tarfile's "r|xz" stops after the first). Input that ends inside a stream raises ArchiveRefused, and
    bytes after a stream that begin no other (XZ's null stream padding apart) raise LZMAError."""

    def __init__(self, raw):
        self.raw, self.dec, self.left = raw, None, b""

    def readable(self):
        return True

    def _input(self) -> bytes:
        data, self.left = self.left or self.raw.read(1 << 16), b""
        return data

    def readinto(self, buf) -> int:
        while True:
            if self.dec is None:                        # between streams
                data = self._input()
                if not data:
                    return 0                            # the input ends after a whole stream
                data = data.lstrip(b"\0")
                if not data:
                    continue                            # stream padding
                self.left, self.dec = data, lzma.LZMADecompressor(lzma.FORMAT_XZ)
            if self.dec.eof:
                self.left, self.dec = self.dec.unused_data, None
                continue
            data = self._input() if self.dec.needs_input else b""
            if self.dec.needs_input and not data:
                raise ArchiveRefused(UNREADABLE)        # the input ends inside a stream
            out = self.dec.decompress(data, max_length=len(buf))
            if out:
                buf[:len(out)] = out
                return len(out)


def archive_texts(fileobj):
    """Each text member of the .tar.xz that ``fileobj`` reads, one at a time. The archive streams through xz and tar,
    so at most one member is held, and nothing is written to disk. Every XZ stream is read, and to its end: what
    follows tar's end marker is read too, so a cut trailer is found. An archive that does not unpack, or that
    passes a limit, raises ArchiveRefused, because an archive the scan could not read is no clean one."""
    total = entries = 0
    try:
        stream = io.BufferedReader(_XzStreams(fileobj))
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            for ti in tf:
                entries += 1
                if entries > ARCHIVE_MEMBERS_MAX:
                    raise ArchiveRefused(TOO_LARGE)
                if not ti.isfile():
                    continue
                if ti.size > ARCHIVE_MEMBER_MAX or total + ti.size > ARCHIVE_TOTAL_MAX:
                    raise ArchiveRefused(TOO_LARGE)
                data = tf.extractfile(ti).read(ARCHIVE_MEMBER_MAX + 1)
                total += len(data)
                if len(data) != ti.size:
                    raise ArchiveRefused(UNREADABLE)
                if b"\0" not in data[:8192]:
                    yield data.decode("utf-8", errors="replace")
        while chunk := stream.read(1 << 16):            # to the last stream's end, within the total's limit
            total += len(chunk)
            if total > ARCHIVE_TOTAL_MAX:
                raise ArchiveRefused(TOO_LARGE)
    except (lzma.LZMAError, tarfile.TarError, EOFError, OSError) as e:
        raise ArchiveRefused(UNREADABLE) from e


def scan(patterns: dict[str, re.Pattern]) -> list[str]:
    """`path: kind: count` for each finding in the files git tracks."""
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True, capture_output=True).stdout
    files = [rel for rel in listing.decode("utf-8", "surrogateescape").split("\0") if rel]
    path_patterns = {kind: p for kind, p in patterns.items() if kind not in FOLDER_KINDS}

    def one(rel: str) -> list[str]:
        found = {kind + IN_PATH: n for kind, n in hits(rel, path_patterns).items()}
        path = ROOT / rel
        if path.is_file() and not path.is_symlink() and not THIRD_PARTY.fullmatch(rel):
            if rel.endswith(".tar.xz"):
                try:
                    with path.open("rb") as f:
                        for text in archive_texts(f):
                            for kind, n in hits(text, patterns).items():
                                found[kind + IN_ARCHIVE] = found.get(kind + IN_ARCHIVE, 0) + n
                except ArchiveRefused as e:
                    found[str(e)] = 1
            else:
                data = path.read_bytes()
                if b"\0" not in data[:8192]:
                    found.update(hits(data.decode("utf-8", errors="replace"), patterns, ALLOWED.get(rel)))
        return [f"{rel}: {kind}: {n}" for kind, n in sorted(found.items())]

    return [line for lines in lint_pool.scan_all(one, files) for line in lines]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--words", type=Path, default=WORDS_FILE, help="the private word file (default %(default)s)")
    args = ap.parse_args(argv)
    words: dict[str, tuple[str, ...]] = {}
    if args.words.exists():
        try:
            words = read_words(args.words)
        except (OSError, ValueError) as e:
            print(f"privacy_scan: cannot read the word file: {e}", file=sys.stderr)
            return 2
    else:
        print(f"privacy_scan: no word file at {args.words.relative_to(ROOT) if args.words == WORDS_FILE else args.words}, so "
              "only the generic shapes were checked", file=sys.stderr)
    found = scan(patterns_for(words))
    for line in found:
        print(line)
    if found:
        print(f"privacy_scan: {len(found)} file(s) hold an identifying value. Remove each value, or give a public "
              "one a reasoned entry in ALLOWED in scripts/privacy_scan.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
