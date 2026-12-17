#!/usr/bin/env python3
"""secret_lint.py: refuse a tracked file that holds a credential-shaped string.

    python3 scripts/secret_lint.py              scan the working-tree copy of each tracked file
    python3 scripts/secret_lint.py --history    scan every line, commit message and tag message any commit
                                                or tag on any ref ever added (slow: run it once before the
                                                repository or an archive of it is published)
    python3 scripts/secret_lint.py --selftest   every pattern fires on a planted probe
    python3 scripts/secret_lint.py --smoke      the binary redacts one fixed text

Secrets stay out of the repository, and code reads them by path from ~/.config/<service>/. This scans every tracked file (binary files included, edits before
they are staged too) for the shapes of the tokens this project uses or could leak. A finding prints its
path, line and the pattern's name, never the string itself: a path that holds one prints redacted, and
git's own error text is never echoed, because the output lands in logs. A git error refuses rather
than passing. The patterns need a token's full length, so a prefix written in prose (`ghp_...`) is not
a finding. A private-key header alone is one, so a doc that names the header writes it broken in two.

The judge is the kg-check binary's `secrets` subcommand (scripts/kg-check/src/secrets.rs), the only one:
its one table holds every pattern below, renders the pattern git grep runs and judges each match, and it
runs the scans with git as the reader. This file checks its arguments, finds the binary through
scripts/kg_check.py beside it (the stamp check: a missing, stale, unstamped or broken binary is refused with
a message naming `make kg-check`, and no environment switch brings a Python judge back, KG_CHECK_NATIVE=0
included), prints the binary's lines and keeps the exit codes: 0 clean, 1 for findings or a refusal, 2 for
usage. Its redact, findings and safe_path are thin wrappers over the binary, for tools that must scrub a text
before it leaves the machine.

On any failure of the binary (a refusal, another exit status, an answer that is cut short, malformed or late) this
caller prints only its own words, each naming `make kg-check` or what to check, and never anything the binary
wrote: a refusal's kind is its exit status alone (REFUSED). Named limit: the stamped judge's successful answers are
trusted. On exit 0 with a well-framed answer, this caller prints the paths, line numbers and pattern names the judge
gave and cuts the spans it gave, and it cannot tell a false answer there from a true one. The stamp check, asked at
every call, is a freshness check and not an attestation: the stamp is the binary's own statement of the sources it
was built from, so a stale build is refused, but a binary that states the right stamp and answers falsely is not.

Two kinds of pattern:

- Vendor and prefixed shapes: GitHub, Anthropic, OpenAI, Modal and Slack tokens, private-key blocks,
  CUDA Explorer's prefixed tokens (a hosted studio's `kgs-` tokens and its KernelBox owner token `sk-kbox-`), the KernelBox bundle and script paths' secret
  (`kbox/bundle/<64 hex>`, `kbox/script/<64 hex>`) and the gateway's secret path in a URL
  (`https://host:port/<24 hex>/`).
- CUDA Explorer's unprefixed secrets: KernelBox, agent and owner tokens are secrets.token_urlsafe(32), the
  actor key is hex, and the gateway's password and secret path come from studio/gateway/setup.sh. So
  "secret assignment" finds a value of 16 characters or more under a secret's name (a name with token,
  secret, password, pass, actor_key and the like, or the self-host's "owner"), in an assignment, a
  key, a subscript, a call's quoted argument or a command-line flag; an Authorization header's Bearer
  or Basic credential; any other token_urlsafe(32)-shaped string with a digit in it; a lone value in a
  file whose name says it holds a token or a secret; and such a token in a file's name. random_secret
  keeps a value only when it looks generated, so a digest, an identifier, a lexer token in data or a
  placeholder is not a finding, and an unquoted value that reads as code (`= Type(`, `: Type`, a value
  after a bare blank or comma) needs a digit or the env-file form NAME=value.

Also a password written with its user (https://user:<pw>@host, curl -u user:<pw>), a token in a URL's or a
home folder's path, and the staged copy of a file whose working copy differs. A file or object too large to
read whole is a finding, not a pass.

Known limits: a base64url SHA-256 digest has token_urlsafe(32)'s shape and is a finding wherever it
stands alone with a digit in it, in a URL's path too, and so is one written after a turned-down value and a
colon in the tree scan; a vendor token whose body reads as words is taken for a slug, which none of
400,000 real kgs- bodies were, though one can be built; about 1 in 1,000 real tokens standing with no secret's
name beside them has no digit or reads as an identifier and is missed; a value split over two lines (a YAML
block, a Kubernetes env entry whose value is not token-shaped) or base64-wrapped is missed, and so is a .netrc
password. The history scan cannot see objects no ref reaches (a reflog or loose garbage), so a tarball of .git
itself is not covered by it, and it refuses a shallow clone or a grafted history rather than reading part of
it. A token in a URL's path followed by `.`, `~` or `%` is reported by the tree scan and missed by the history
scan.
"""
import base64
import importlib.util
import os
import random
import re
import string
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSIGNMENT_NAME = "secret assignment"
UNREAD = "too large to read whole"
FIX = ("build it with `make kg-check`; the secret lint has no judge but this binary, so KG_CHECK_NATIVE=0 does "
       "not apply to it")

#: scripts/kg_check.py, loaded from beside this file once
_KG = None

#: How long one call of the binary may take before it is stopped and the call refuses, in seconds. Generous: a text
#: call (findings, redact, safe_path) takes well under a second even on the selftest's 2 MB inputs, and the tree and
#: history scans of a large repository take minutes.
TEXT_SECONDS = 300
TREE_SECONDS = 3600
HISTORY_SECONDS = 12 * 3600
#: Each kind of refusal the binary's tree and history scans make, by its exit status, with this caller's own words
#: for it, each naming what to check; on a text call these statuses get the general failure message. The binary's
#: table is REFUSED in scripts/kg-check/src/secrets/scan.rs, and extra-tests/dev/test_secret_lint.py checks that the two agree. The
#: binary's stderr is read and dropped: on any failure, nothing the binary wrote is relayed.
REFUSED = {
    3: ("git", "secret_lint: a git command the scan needs failed or could not be started; check that git runs in "
               "this checkout and that its repository is whole"),
    4: ("shallow", "secret_lint: this clone is shallow or grafted, so its history is cut short; scan a full clone "
                   "(git fetch --unshallow, or remove info/grafts)"),
    5: ("unreadable", "secret_lint: a file `git ls-files` lists could not be read, and a file it cannot read is not "
                      "clean; check that this user can read every tracked file"),
}
#: Where a lone surrogate's stand-ins come from: the whole blocks of 2,048 code points in the private use planes 15
#: and 16 (each plane's last block holds its two noncharacters, so 31 whole blocks a plane). A text with a lone
#: surrogate has U+D800..U+DFFF mapped onto the first block it holds no character of (see Binary._encode).
STANDIN_BLOCKS = tuple(range(0xF0000, 0xF0000 + 31 * 0x800, 0x800)) + tuple(range(0x100000, 0x100000 + 31 * 0x800, 0x800))
_PRIVATE = re.compile("[\U000F0000-\U0010FFFF]")
NO_STANDIN = ("secret_lint: the text holds a lone surrogate and a character of every private use block that could "
              "stand in for it, so it cannot be judged; this is a property of the text, not of the kg-check binary "
              "or its build, and it is no pass")


def _kg():
    """scripts/kg_check.py beside this file, loaded once: the stamp check and the bounded run of the binary."""
    global _KG
    if _KG is None:
        path = os.path.join(HERE, "kg_check.py")
        if not os.path.isfile(path):
            raise SystemExit("secret_lint: there is no kg_check.py beside %s to find the kg-check binary with; %s"
                             % (os.path.basename(__file__), FIX))
        spec = importlib.util.spec_from_file_location("kg_check", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _KG = module
    return _KG


def binary():
    """The kg-check binary, found and stamp-checked by kg_check.binary() (KG_CHECK_BIN, else the crate's build beside
    this file). A refusal exits 1, which callers read as a failure to retry, never as a refusal of their arguments
    (exit 2). kg_check.binary() asks the stamp at every call, not once per
    process: a binary replaced during a run must be refused at its next call."""
    kg = _kg()          # outside the try, so a missing kg_check.py's refusal keeps its words
    try:
        return kg.binary(FIX)
    except SystemExit:
        raise SystemExit(1) from None       # kg_check printed its refusal, in its own words


def _broken(what):
    """A refusal for a binary that did not answer as it must. It prints nothing the binary wrote, which a broken
    binary could fill with the text it was sent."""
    return SystemExit("secret_lint: the kg-check binary %s; %s" % (what, FIX))


class Binary:
    """The judge: the kg-check binary's `secrets` subcommand. Each method is main's function of the same name; a
    refusal is SystemExit with this caller's own words. The selftest takes any object with these methods, so the
    lane's shadow run can ask main's secret_lint.py the same questions.

    Every answer is framed (src/secrets.rs): records each ended by a NUL, then a last line `end <counts>` written
    after every record. An answer without its end mark, with a count that does not match, or that does not parse is
    a refusal, so an empty, cut or garbled answer never passes for a clean one.

    The binary runs in this process's own session and process group, as main's git did, so timeout(1), a terminal's
    Ctrl-C or hang-up stops it and its git children with this process. On this caller's own time limit it is killed
    and reaped (kg_check.run_bounded), and the binary starts each git child so that the child dies with it."""

    def _run(self, args, data=b"", env=None, seconds=None):
        seconds = seconds or TEXT_SECONDS
        exe = binary()
        try:
            answer = _kg().run_bounded([exe, "secrets", *args], data, seconds, env)
        except OSError as e:
            raise _broken("does not run (%s)" % type(e).__name__) from None
        if answer is None:
            raise _broken("gave no answer in %d s and was stopped" % seconds)
        out, _err, rc = answer          # its stderr is dropped: nothing the binary wrote is relayed on a failure
        if rc in REFUSED and args[0] in ("tree", "history"):     # only a scan refuses; a text call never does
            raise SystemExit(REFUSED[rc][1])
        if rc != 0:
            raise _broken("failed (exit %d)" % rc)
        return out

    @staticmethod
    def _answer(out, extra=0):
        """(records, other counts) of a framed answer whose end mark holds the record count and `extra` more counts."""
        try:
            if not out.endswith(b"\n"):
                raise ValueError
            body, nul, mark = out[:-1].rpartition(b"\0")
            fields = mark.split(b" ")
            if fields[0] != b"end" or len(fields) != 2 + extra or not all(f.isdigit() for f in fields[1:]):
                raise ValueError
            records = [r.decode() for r in body.split(b"\0")] if nul else []
            if int(fields[1]) != len(records):
                raise ValueError
            return records, [int(f) for f in fields[2:]]
        except (ValueError, UnicodeDecodeError):
            raise _broken("gave an answer that is cut short or malformed") from None

    @staticmethod
    def _encode(s):
        """(bytes, block): s as the binary reads it, UTF-8, and the first code point of the block that stood in for
        its lone surrogates, or None when it holds none. UTF-8 cannot hold a lone surrogate, so U+D800..U+DFFF are
        mapped one to one onto the first of STANDIN_BLOCKS of which s holds no character: no stand-in can meet a
        character s already holds, so every count is main's (one character for one, so the 64 and 128 character
        limits fall where main's fall, and distinct characters stay distinct). When s holds a character of every
        block, it is refused (NO_STANDIN), never judged by a guess. A stand-in and a surrogate are alike in every
        test the judge makes: neither is ASCII, so neither is in any of the patterns' ASCII classes (space under
        re.ASCII, word, value) and both are in every negated one; neither is a letter (str.isalpha, \\p{L}), a digit
        (\\d) or a blank in Unicode either; and neither has a case."""
        try:
            return s.encode(), None
        except UnicodeEncodeError:
            pass
        used = set()
        for c in _PRIVATE.findall(s):
            plane = 0xF0000 if ord(c) < 0x100000 else 0x100000
            used.add(plane + ((ord(c) - plane) & ~0x7FF))
        block = next((b for b in STANDIN_BLOCKS if b not in used), None)
        if block is None:
            raise SystemExit(NO_STANDIN)
        return s.translate({c: block + c - 0xD800 for c in range(0xD800, 0xE000)}).encode(), block

    @classmethod
    def _text(cls, s):
        return cls._encode(s)[0]

    def findings(self, text, fragment=False):
        records, _ = self._answer(self._run(["findings", *(["--fragment"] if fragment else [])], self._text(text)))
        try:
            return [(int(n), name) for n, name in (r.split("\t", 1) for r in records)]
        except ValueError:
            raise _broken("gave an answer that is cut short or malformed") from None

    def redact(self, text, seconds=None):
        """text with the binary's spans replaced by <redacted>, cut from the caller's own str, so every character
        outside them is the caller's own, a lone surrogate included. seconds: the call's limit (TEXT_SECONDS)."""
        records, (chars,) = self._answer(self._run(["redact"], self._text(text), seconds=seconds), extra=1)
        if chars != len(text):
            raise _broken("judged a text of another length")
        out, at = [], 0
        try:
            for r in records:
                start, end = (int(x) for x in r.split(" "))
                if not at <= start <= end <= len(text):
                    raise ValueError
                out += [text[at:start], "<redacted>"]
                at = end
        except ValueError:
            raise _broken("gave an answer that is cut short or malformed") from None
        return "".join(out) + text[at:]

    def safe_path(self, path):
        """path redacted by the binary, each stand-in it sent for a lone surrogate turned back into that surrogate, so
        a path from os.fsdecode comes back naming the same file, as main's did."""
        data, block = self._encode(path)
        out = self._run(["safe-path"], data)
        try:
            if not out.endswith(b"\n"):
                raise ValueError
            body, nul, mark = out[:-1].rpartition(b"\0")
            safe = body.decode()
            if not nul or mark != b"end %d" % len(safe):
                raise ValueError
        except (ValueError, UnicodeDecodeError):
            raise _broken("gave an answer that is cut short or malformed") from None
        if block is not None:       # the block holds no character of path's own, so each one there is a stand-in
            safe = safe.translate({block + i: 0xD800 + i for i in range(0x800)})
        return safe

    def history_text(self, raw, path, commit):
        """`<commit>: pattern name` for each finding in raw, a piece of a file at path in commit. A finding names the
        commit and the pattern only, never the path or any text of raw, so no stand-in can come back in one."""
        data = self._text(path) + b"\0" + self._text(commit) + b"\0" + raw
        return set(self._answer(self._run(["history-text"], data))[0])

    def unnamed_token(self, value):
        records, _ = self._answer(self._run(["unnamed-token"], self._text(value)))
        if records not in (["1"], ["0"]):
            raise _broken("gave an answer that is cut short or malformed")
        return records == ["1"]

    def names(self):
        return self._answer(self._run(["names"]))[0]

    def grep_pattern(self):
        records, _ = self._answer(self._run(["grep-pattern"]))
        if len(records) != 1:
            raise _broken("gave an answer that is cut short or malformed")
        return records[0]

    @staticmethod
    def _scan_args(git, cap, piece):
        return ((["--git", git] if git != "git" else []) + (["--file-cap", str(cap)] if cap else [])
                + (["--piece", str(piece)] if piece else []))

    def scan(self, root, git="git", cap=None, env=None):
        out = self._run(["tree", root, *self._scan_args(git, cap, None)], env=env, seconds=TREE_SECONDS)  # noqa
        return self._answer(out)[0]

    def scan_history(self, root, git="git", cap=None, piece=None, env=None):
        out = self._run(["history", root, *self._scan_args(git, cap, piece)], env=env, seconds=HISTORY_SECONDS)
        return self._answer(out)[0]


_JUDGE = Binary()


def findings(text, fragment=False):
    """[(line number, pattern name)] for each credential-shaped string in text (the binary's findings)."""
    return _JUDGE.findings(text, fragment)


def redact(text, seconds=None):
    """text with each credential-shaped string replaced by <redacted> (the binary's redact); a caller may pass a
    shorter limit than TEXT_SECONDS in seconds, so a hung binary refuses inside the loop's limit."""
    return _JUDGE.redact(text, seconds)


def safe_path(path):
    """path redacted, with each part that could hold a generated value replaced whole (the binary's safe_path)."""
    return _JUDGE.safe_path(path)


def scan(root):
    """`path:line: pattern name` for each finding in the files git's index holds (the binary's tree scan)."""
    return _JUDGE.scan(root)


def scan_history(root):
    """`<commit sha12>: pattern name` for each credential-shaped string some commit added (the binary's history scan)."""
    return _JUDGE.scan_history(root)


def _cpu():
    """This process's CPU time and that of its children it waited for, so a judge's CPU time counts whether it runs
    here or in the binary (CPU time, which a busy machine does not stretch)."""
    import resource
    import time
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def selftest(judge=None):
    """Every pattern and rule fires on a planted probe and stays quiet on a clean one, in findings, the tree scan and
    the history scan, asked of ``judge`` (the binary unless one is given). Its git runs with GIT_* dropped from the
    environment, so a hook's GIT_INDEX_FILE never points it at the caller's index. A failing case is named by its
    label or its index, never by its text, which is credential-shaped."""
    judge = judge or _JUDGE
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def run(*a, **k):
        """A git run that plants the cases. Its argv can hold a planted token (a file name, a commit's or a tag's
        message), so a failure refuses in fixed words, never with the command."""
        try:
            return subprocess.run(*a, env=env, **k)
        except subprocess.CalledProcessError as e:
            raise SystemExit("secret_lint selftest: a git command that plants the cases exited %d" % e.returncode) \
                from None

    token, plain, hex_key, probes, secrets, clean = _cases()
    bad = [n for n, p in probes.items() if [x[1] for x in judge.findings("x = '%s'\n" % p)] != [n]]
    pairs = "KBOX_MCP_TOKENS=" + plain + ":alice," + plain[::-1] + ":bob"
    if judge.redact(pairs) != "KBOX_MCP_TOKENS=<redacted>:alice,<redacted>:bob":
        bad.append("redact leaves a pair of KBOX_MCP_TOKENS' list")
    for i, (before, value) in enumerate(secrets):
        text = before + value + ('"' if before.endswith('"') and '"' not in value else "")
        want = ["gateway secret path"] if before == "https://gw.host/" else [ASSIGNMENT_NAME]
        if [x[1] for x in judge.findings(text)] != want or value[:12] in judge.redact(text):
            bad.append("secret form %d: no finding, or no redaction" % i)
        if not judge.history_text(text.encode(), "", "c"):
            bad.append("secret form %d: the history scan's line check drops it" % i)
    if judge.redact("GW_PASS=" + token) != "GW_PASS=<redacted>":
        bad.append("redact does not keep a secret assignment's name and drop its value")
    vendor_inside = "x-kbox-token: " + "Q7rZk2Lm" + "-a" + "k-P9xV4tB8" + "nW3yHcJ6" + "uF1sDg5K" + "aR0eYp2X"
    if judge.redact(vendor_inside) != "x-kbox-token: <redacted>":
        bad.append("redact leaves part of a value that holds a vendor shape")
    # a lone surrogate is one character, as in main: a user part of 64 characters and a password of 128, each
    # holding one, still make a finding, and redact gives back the caller's own characters around the value
    for i, text in enumerate(_surrogate_cases(plain)):
        if [x[1] for x in judge.findings(text)] != [ASSIGNMENT_NAME]:
            bad.append("lone surrogate case %d: no finding" % i)
        if judge.redact(text) != text.rsplit(":", 1)[0] + ":<redacted>":
            bad.append("lone surrogate case %d: redact changes the text outside the value" % i)
    bad += ["the history scan's line check drops %s" % n for n, p in probes.items()
            if not judge.history_text(p.encode(), "", "c")]
    bad += ["clean form %d is a finding" % i for i, c in enumerate(clean) if judge.findings(c)]
    # CPU time, not wall time, which a busy machine stretches: a quadratic scan still grows past the bound
    # with the input, and an idle wait for the CPU does not count
    for i, slow in enumerate(_slow_inputs(token)):
        t = _cpu()
        judge.findings(slow)
        spent = _cpu() - t
        if spent > 2:
            bad.append("slow input %d takes %.1f CPU s, so findings is not linear" % (i, spent))
    if set(probes) != set(judge.names()) | {ASSIGNMENT_NAME}:
        bad.append("a pattern without a probe")
    bad += _planted(judge, env, run, probes, token, plain, hex_key)
    for b in bad:
        print("secret_lint selftest: %s" % b)
    return 1 if bad else 0


def _surrogate_cases(plain):
    """The case at both limits of curl's -u: a user part of 64 characters and a password of 128, each holding
    one lone surrogate."""
    lone = "\ud800"
    return ["curl -u " + "u" * 63 + lone + ":" + plain[:16], "curl -u admin:" + (plain * 3)[:127] + lone,
            # a value that also holds U+F0000, which a stand-in must never meet (12 distinct characters)
            "curl -u admin:" + ("Q2z3W4m5R6" + lone + "\U000f0000") * 2]


def _slow_inputs(token):
    """The timing inputs: main's four, then two of 2 MB that a vendor search must take in one pass: many gateway
    paths with a port and none behind a proxy, and a Slack token whose run holds the start of an OpenAI key, once
    per unit of one long line."""
    gateway = "https://" + "h:4444/" + "0123456789abcdef" + "01234567" + "\n"
    slack = "xo" + "xb-" + "a" * 20 + "-s" + "k-" + "aaaa_-"
    return ("token_" * 12000, "token" + " " * 16000, ("token=" + token + "\n") * 8000,
            ('token_sha256="%s";' % token) * 16000,       # bare tokens against named spans
            gateway * (2_000_000 // len(gateway)), slack * (2_000_000 // len(slack)))


def _drawn_passwords():
    """Made-up gateway passwords in the shape studio/gateway/setup.sh gives one (`openssl rand -base64 18 | tr -d
    '/+=' | cut -c1-22`: letters and digits), drawn here from a fixed seed, so every run tests the same values and
    none of them is or was any gateway's: ``(no_digit, short, few, camel, camel5, basic)``.
    - ``no_digit`` is 22 letters of both cases.
    - ``short`` is 18 letters and digits, as setup.sh's is when its base64 held six / or + characters.
    - ``few`` is 18 letters of exactly nine kinds, enough for a password's name (eight) and too few for the general
      rule (ten).
    - ``camel`` is 20 letters that read as two capitalised words, and ``camel5`` 20 that read as five, as a draw now
      and then does.
    - ``basic`` is 23 letters and digits, a Basic header's value whose length is no multiple of four.
    The draw makes sure of the length, the alphabet, both cases, the digits and the count of kinds. The judge's
    other conditions (its entropy floor, not reading as words, no placeholder prefix) are left to the seed: the
    values never change, and the selftest itself fails if one of them misses its case. Only Random.random() is
    used, because it is the one method whose sequence Python keeps across versions for a given seed (a str seed
    goes through sha512, so neither hash randomisation nor the platform changes it)."""
    rng = random.Random("secret_lint selftest GW_PASS")
    letters, alnum = string.ascii_letters, string.ascii_letters + string.digits

    def pick(alphabet):
        return alphabet[int(rng.random() * len(alphabet))]

    def draw(alphabet, n, ok):
        while True:
            s = "".join(pick(alphabet) for _ in range(n))
            if ok(s):
                return s

    def distinct(alphabet, k):
        out = []
        while len(out) < k:
            c = pick(alphabet)
            if c not in out:
                out.append(c)
        return out

    def mixed(s):
        return any(c.islower() for c in s) and any(c.isupper() for c in s)

    def capitalised(s, starts):
        return "".join(c.upper() if i in starts else c for i, c in enumerate(s))

    no_digit = draw(letters, 22, lambda s: mixed(s) and len(set(s)) >= 12)
    short = draw(alnum, 18, lambda s: mixed(s) and any(c.isdigit() for c in s) and len(set(s)) >= 13)
    few = distinct(string.ascii_lowercase, 4) + distinct(string.ascii_uppercase, 5)
    few += [pick(few) for _ in range(9)]
    for i in range(len(few) - 1, 0, -1):            # shuffled with random() alone
        j = int(rng.random() * (i + 1))
        few[i], few[j] = few[j], few[i]
    few = "".join(few)
    camel = capitalised(draw(string.ascii_lowercase, 20, lambda s: len(set(s)) >= 12), (0, 8))
    camel5 = capitalised(draw(string.ascii_lowercase, 20, lambda s: len(set(s)) >= 12), (0, 4, 8, 12, 16))
    basic = draw(alnum, 23, lambda s: mixed(s) and any(c.isdigit() for c in s) and len(set(s)) >= 14)
    assert len(no_digit) == 22 and no_digit.isalpha() and mixed(no_digit), "no_digit is 22 letters of both cases"
    assert len(short) == 18 and short.isalnum() and not short.isalpha(), "short is 18 letters and digits"
    assert len(few) == 18 and few.isalpha() and len(set(few)) == 9, "few is 18 letters of nine kinds"
    assert len(camel) == 20 and camel.isalpha() and sum(c.isupper() for c in camel) == 2, "camel is two words"
    assert len(camel5) == 20 and camel5.isalpha() and sum(c.isupper() for c in camel5) == 5, "camel5 is five words"
    assert len(basic) == 23 and basic.isalnum() and len(basic) % 4, "basic is 23 letters and digits"
    return no_digit, short, few, camel, camel5, basic


def _cases():
    """(token, plain, hex_key, probes, secret forms, clean forms): the selftest's cases, which the lane's shadow run
    also asks of both judges."""
    # each probe is assembled here so that this file holds no token-shaped string itself
    token = "aVMl8qss" + "jxyrrCvj" + "qlhyi_3Y" + "A2jMJ0L2" + "aAPtESty" + "5Hw"     # token_urlsafe(32), holds "tESt"
    plain = "Q7rZk2Lm" + "P9xV4tB8" + "nW3yHcJ6" + "uF1sDg5K" + "aR0eYp2X" + "c8v"      # token_urlsafe(32), no words
    hex_key = "9f3c" + "a17e" + "4b08" + "d25c" + "e6f1" + "3a97"                   # token_hex(12): GW_PREFIX
    no_digit, short, few, camel, camel5, basic = _drawn_passwords()   # made here; they match no gateway
    probes = {
        "GitHub token": "gh" + "s_" + "12345_" + "a1" * 18 + ".x-y",
        "GitHub fine-grained token": "github" + "_pat_" + "B2" * 31,
        "Anthropic key": "sk-" + "ant-" + "c3" * 21,
        "KernelBox owner token": "sk-" + "kbox-" + token,
        "OpenAI key": "sk-" + "proj-" + "d4" * 21,
        "studio token": "kg" + "s-" + token,
        "Modal token": "a" + "k-" + "e5" * 12,
        "Slack token": "xa" + "pp-" + "1234567890-" * 3,
        "Slack webhook": "hooks.slack.com/services/" + "T0123/" + "B0123/" + "abcdefghij" * 2,
        "private key": "-----BEGIN " + "PGP PRIVATE" + " KEY BLOCK-----",
        "KernelBox bundle path": "kbox/" + "script/" + hex_key * 2 + hex_key[:16] + "/S/kbox_install.py",
        "gateway secret path": "https://" + "203.0.113.9:" + "4444/" + hex_key + "/lineinfo/",
        ASSIGNMENT_NAME: "KBOX_MCP_" + "TOKEN=" + token,
    }
    # each way this repo writes one of its own secrets is one finding, and redact drops the value
    secrets = [
        ("KSCOPE_ACTOR_KEY=", hex_key * 2), ("GW_PREFIX=", hex_key), ("KBOX_BUNDLE_TOKEN=", hex_key * 2 + hex_key[:16]),
        ("GW_PASS=", no_digit),                  # setup.sh's, no digit
        ("GW_PASS=", short),                      # setup.sh's, cut short by /+=
        ("export KBOX_MCP_TOKEN=", token), ('{"owner": "', token), ('{"owner":"', token),
        ("Authorization: " + "Bearer ", token), ('{"Authorization": "bearer ', token),
        ("Authorization: " + "Bearer ", hex_key * 2), ("Authorization: " + "Basic ", basic),       # unpadded, 23
        ("Authorization: " + "Basic ", base64.b64encode(("admin:" + no_digit).encode()).decode()),    # padded, 40
        ('os.environ["KBOX_MCP_TOKEN"] = "', token), ('cfg["token"] = "', token),
        ('os.environ.setdefault("KBOX_MCP_TOKEN", "', token), ('KBOX_MCP_TOKEN: str = "', token),
        ('"KBOX_MCP_TOKEN = \\"', token), ('{\\"token\\": \\"', token), ("kbox --token ", token),
        ("SIGNING_KEY=", plain[:30] + "=="), ("KBOX_TOKEN := ", token), ("token = b'", token), ('{"', plain + '": "agent"}'), ('    "', plain + '",'),
        ('KBOX_MCP_TOKENS=" ', plain + ':alice"'), ('KBOX_MCP_TOKENS="stub:alice, ', plain + ':bob"'),
        ('{"', plain + '": "' + "a" * 50 + '"}'), ("        value: ", plain), ("  - ", plain), ("<token>", plain + "</token>"),
        ('token = f"', token), ("https://u:", plain + "@host/"), ("KBOX_MCP_TOKEN=", plain + "."), ("gh secret set KBOX_MCP_TOKEN --body ", plain),
        # names: the bundle token in lower case, credentials, the key names with - and every key name, a bare
        # pass; a hex value under the signing key and in a Basic header, which only those names make count
        ("bundle_token = '", hex_key * 2 + hex_key[:16]), ("DB_CREDENTIAL=", hex_key), ("db_creds: '", hex_key), ("creds = '", hex_key),
        ("kbox --actor-key ", hex_key * 2), ("X-API-Key: ", plain), ("API_KEY=", plain[:30]), ("ACCESS_KEY=", plain[:30]),
        ("private_key = '", plain), ("DB_PASS=", plain[:22]), ("PASS=", short),
        ("SIGNING_KEY=", hex_key), ("Authorization: " + "Basic ", hex_key),
        ("KSCOPE_ACTOR_KEY=", hex_key[:12] + "abc" + "def" + hex_key[:6] + hex_key),   # hex holds abcdef now and then
        # setup.sh's password: with too few distinct characters for the general rule, and unquoted in YAML
        ("GW_PASS=", few), ("GW_PASS: ", no_digit),
        ("GW_PASS: ", "kQzXwPbN7" + "PqrTuvWxy"),      # digits then capitalised words, but no capital first
        ("GW_PASS: ", "Kqzw7" + "PqrTuvWxyZab"),         # a type's shape, but with one digit
        ("GW_PASS: ", "kqzw77" + "PqrTuvWxyZab"),        # a type's shape, but with no capital first
        ("GW_PASS: ", "QweRtyUio" + "PasDfgHjk"),          # capitalised, but words of two lower-case letters
        ("TF_VAR_gw_pass=", camel), ("TF_VAR_gw_pass=", camel5),  # setup.sh's shape, CamelCase by chance
        ("(curl -u admin:", short + ")"),     # a password with a ) after it
        # a password with its user, and a token in a URL's and a home folder's path
        ("curl -u admin:", short), ("https://admin:", short + "@gw.host/"),
        ("https://gw.host/agent/", plain + "/mcp"), ("~/.config/cuda-explorer/", plain + "/x"),
        ("https://gw.host/files/", plain + "/" + "a" * 43),        # a token before a later segment of 43
        # a gateway's secret path behind a proxy, with no port
        ("https://gw.host/", hex_key + "/lineinfo/"),
    ]
    clean = ["see ghp_... in the docs", "sk-learn", "ak-47", "task-runner", "-----BEGIN PUBLIC KEY-----",
             # a digest under a bare token, a placeholder, a digest's own name, a path under a secret's name,
             # identifiers, a repeated chunk, git commits and a rule under secrets' names, prose, a digest
             '"token": "' + "ab12" * 16 + '"', "GW_PASS=" + "dead" + "beef" * 6,
             "token_sha256 = " + token, "secret_file = /home/someone/.config/kbox/tokens_json_here",
             "token = Parse" + "InstructionB64" + "Value2NodeKind", "token = LLVMNVPTX" + "InstructionOperandKindID",
             "api_key=" + "Xy7Q" * 8, 'SECRET = "KBOX_' + 'JAIL_SECRET_7f3a"',
             "secret_lint_rev=" + "0f3c" * 10, "SECRET=" + hex_key + hex_key[:16], "password_policy=MinLength12" + "UpperLowerDigit",
             "the secret: " + "NvidiaBlackwell" + "B200SXM5Node80GB", "if token is None: return",
             "the token passed to kbox_run_compiled", '"' + "f0e1d2c3" * 8 + '",',
             "private_key = Ed25519" + "PrivateKey.generate()", "def sign(signing_key: Ed25519" + "PrivateKey):",
             "api_key: ApiKey" + "Credential = None", "password: Password" + "HashModel", "lowering_pass = NVPTX" + "LowerArgsPass",
             "the password Ed25519" + "PrivateKey is used", "signing_key, VerifyKey" + "Ed25519Impl",
             "for token, ComputeShader" + "InstructionOperandNodeTypeFlag in rows:",
             '"parseHTTPAuthToken' + 'ForNewRPCServerWithTLSKey",', "Authorization: " + "Basic dXNlcm5hbWU6" + "cGFzc3dvcmQ=",
             "ACCESS_KEY=AKIAIOS" + "FODNN7EXAMPLE", 'api_key = "AlphabetSoup' + 'Machinery"',
             '"x": "' + plain + '",', '"integrity": "sha512-' + plain + '+' + plain + '=="',
             '"data": "eJyz8j8yk' + "+" + plain + '/' + plain + '="',
             '    "d2_OMMA_SF_16864_' + 'F32_E2M1_E2M1_UE4M3_4X_s20": {', 'PYTHON_APIKEY=token["shell' + 'secret"], NVCC_APIKEY=token["shell' + 'secret"]',
             '        "default_dim_neg1_' + 'largest_false_sorted_false",',
             '  "t_QMMA_SP_16864_F32_' + 'E4M3_E4M3_dep_r1_n64_s1": "' + "09231273" * 8 + '",',
             '"symbol": "_Z28crossentropy_' + 'forward_kernel1PfPKfPKiiii",',
             # crypto types, a host and port in an f-string, minified code after ://, a fixture's placeholder
             # password, an object id with no port and no gateway app, and a webhook path without its /B
             "private_key: Ed25519" + "PrivateKey", "signing_key: Ed25519" + "PrivateKey | None = None",
             'url = f"http://127.0.0.1:{srv.server' + '_address[1]}/x"', 'a="://"+x.test(window.navigator' + '.userAgent);b',
             'e.url="://"+e.u+":"+r.Kq7' + 'mZ.x3pL+"@"+e.h',
             "http://owner:pw-0123456789" + "abcdef@192.0.2.1:3128", "https://api.host/" + hex_key + "/details",
             "http://owner:pw-0123456789" + "xyzq@192.0.2.1:3128", "http://owner:pw-abc" + "defQ7rZk2Lm@192.0.2.1:3128",
             "curl -u user:$env:DATABASE" + "_PASSWORD https://localhost", "compiler --pass=Instruction" + "Combining input.ll",
             '{"creds": "Environment' + 'Variables"}', "https://gw.host/x/" + plain + "=",
             "https://gw.host/x/" + plain + "+abc/",
             "GW_PASS: gatewayPassword" + "SecretQ",
             *("curl -u user:%sGwPass7Secret%s x" % (c, c) for c in "$%{(<["),
             "hooks.slack.com/services/" + "T0123/" + "C0123/" + "k3Jx9QpL2m" * 2,
             # slugs in vendor shapes
             "sk-" + "hynix-hbm3e-memory-bandwidth-notes-for-b200", "kg" + "s-studio-preview-deployment-name-here-today",
             "xo" + "xb-not-a-real-token-for-tests-only",
             # compiler passes under a pass's name
             '{"pass": "LoopVectorize' + 'Pass"}', 'pass="InferAddress' + 'Spaces"', 'lowering_pass = "NVPTXLower' + 'ArgsPass"']
    return token, plain, hex_key, probes, secrets, clean


def _planted(judge, env, run, probes, token, plain, hex_key):
    """The selftest's planted repositories: the tree scan, the staged scan and the history scan, each against the
    files and commits that main's selftest planted."""
    import shutil
    import tempfile
    bad = []
    with tempfile.TemporaryDirectory() as d:     # the git grep stage must agree with the patterns
        run(["git", "init", "-q", "-b", "main", d], check=True)
        git = ["git", "-C", d, "-c", "user.name=selftest", "-c", "user.email=selftest@invalid"]
        scan = lambda **k: judge.scan(d, env=env, **k)                     # noqa: E731
        scan_history = lambda **k: judge.scan_history(d, env=env, **k)    # noqa: E731
        with open(os.path.join(d, "p.txt"), "w") as fh:
            fh.write("".join("é%s\n" % p for p in probes.values()))
        # a binary file, a file named for a token holding a lone token, and a file named after a token
        with open(os.path.join(d, "b.bin"), "wb") as fh:
            fh.write(b"\0token=" + token.encode() + b"\n")
        with open(os.path.join(d, "agent-token"), "w") as fh:
            fh.write(token + "\n")
        with open(os.path.join(d, "report-%s.txt" % token), "w") as fh:
            fh.write(probes["GitHub token"] + "\n")
        with open(os.path.join(d, "notes.md"), "w") as fh:
            fh.write("nothing here\n")
        # a token whose runs between - and _ are short, which only a 43-character window finds in a name
        split = plain[:10] + "-" + plain[10:20] + "_" + plain[20:30] + "-" + plain[30:40]
        if not judge.unnamed_token(split):
            bad.append("the split token is no token: the file-name probe proves nothing")
        # in a longer run, and exactly 43 behind a = that keeps redact()'s token pattern off it
        # and one with a Modal-shaped piece inside it, which redact() would cut out before the run's check
        cut = "report-" + plain[:8] + "-" + plain[8:16] + "-a" + "k-" + plain[:22] + ".txt"
        for name in ("report-%s.txt" % split, "id=%s.md" % split, cut):
            with open(os.path.join(d, name), "w") as fh:
                fh.write(probes["GitHub token"] + "\n")
        # code: a random-looking value with a method called on it, which git grep's fragment ends at the .
        with open(os.path.join(d, "code.py"), "w") as fh:
            fh.write("".join("signing_key = K9xQ2mZ7" + "pL4vB8nR3t%s\n" % tail
                             for tail in (".sign(msg)", "(msg)", "[0]", ")", ".écrire(msg)"))
                     + "gh" + "p_build_artifact_reference_settings_PASSWORD = K9xQ2mZ7" + "pL4vB8nR3t(msg)\n")
        # a secret right behind a turned-down assignment, which git grep must not swallow
        with open(os.path.join(d, "adj.txt"), "w") as fh:
            fh.write("KBOX_MCP_TOKENS=stub_token_for_tests,%s:bob\n" % plain
                     + "token=OrdinaryParserIdentifier;%s\n" % probes["studio token"]
                     + "token_count=1234567890123456 %s\n" % probes["GitHub token"]
                     # a . after a secret: the end of a sentence, before a digit, inside another pattern
                     + "Set KBOX_MCP_TOKEN=%s. Then restart.\n" % plain
                     + "KBOX_MCP_TOKEN=%s.5\n" % plain
                     + "Authorization: Bearer token=%s.\n" % plain)
        pw = _drawn_passwords()[1]
        with open(os.path.join(d, "u.txt"), "w") as fh:     # line 4: a placeholder user part before a path token
            fh.write("curl -u admin:%s\nhttps://admin:%s@gw.host/\nsee https://gw.host/agent/%s/mcp\n" % (pw, pw, plain)
                     + "https://user:password@gw.host/agent/%s/mcp\n" % plain
                     + "gh" + "p_build_artifact_reference_settings_TOKEN=%s\n" % plain
                     # a slug-named assignment whose placeholder value runs into the next assignment
                     + "gh" + "p_build_artifact_reference_settings_TOKEN=PLACEHOLDERVALUE_X_PASS=%s\n" % pw
                     + "gh" + "p_build_artifact_reference_settings: DATABASE_PASSWORD=%s\n" % pw)
        with open(os.path.join(d, "u16.json"), "wb") as fh:
            fh.write(('{"token": "%s"}' % token).encode("utf-16"))
        # big-endian UTF-16 with no byte-order mark, and a file named for a token holding hex in UTF-16
        with open(os.path.join(d, "cafe16.txt"), "wb") as fh:
            fh.write(('café {"token": "%s"}' % token).encode("utf-16-le"))
        with open(os.path.join(d, "cn16.txt"), "wb") as fh:
            fh.write(("# 简体中文配置文件的说明\nDATABASE_PASSWORD=%s\n"
                      % pw).encode("utf-16-le"))
        with open(os.path.join(d, "e16.txt"), "wb") as fh:
            fh.write(("é" * 9 + ' and some text, {"token": "%s"}' % token).encode("utf-16-le"))
        with open(os.path.join(d, "kanji16.txt"), "wb") as fh:
            fh.write(('漢字漢字 {"token": "%s"}' % token).encode("utf-16-le"))
        with open(os.path.join(d, "hist.u16"), "wb") as fh:          # numbers below 256 as uint16, little-endian
            fh.write(bytes(b for i in range(3000) for b in ((i * 37) % 256, 0)))
        with open(os.path.join(d, "u16be.txt"), "wb") as fh:
            fh.write(('{"token": "%s"}' % token).encode("utf-16-be"))
        with open(os.path.join(d, "pull-token"), "wb") as fh:
            fh.write((hex_key * 2 + hex_key[:16] + "\n").encode("utf-16"))
        with open(os.path.join(d, "big-token"), "w") as fh:
            fh.write(plain + "\n" + "# a comment\n" * 500)
        with open(os.path.join(d, "token_sha256.txt"), "w") as fh:
            fh.write(hex_key * 2 + hex_key[:16] + "\n")
        with open(os.path.join(d, "agent_token_%s.json" % plain), "w") as fh:
            fh.write("{}\n")
        run(git + ["add", "."], check=True)
        # staged with a secret, then cleaned in the working tree only
        with open(os.path.join(d, "staged.txt"), "w") as fh:
            fh.write(probes["studio token"] + "\n")
        # a name that is not UTF-8, which macOS file systems refuse to create
        latin = [os.fsencode(d) + b"/st\xe9ged.txt"] if sys.platform != "darwin" else []
        with open(os.path.join(d, "big.dat"), "w") as fh:
            fh.write("plain data\n" * 500)
        with open(os.path.join(d, "huge-token"), "w") as fh:
            fh.write("# a comment\n" * 500)
        with open(os.path.join(d, "array.u16"), "wb") as fh:           # a raw array, staged and then changed
            fh.write(bytes(b for i in range(3000) for b in ((i * 37) % 256, 0)))
        staged = {"staged-cjk.txt": ("漢字" * 20 + ' KBOX_MCP_TOKEN=%s\n' % token).encode("utf-16-le"),
                  "staged.txt": (probes["studio token"] + "\n").encode(),
                  "staged16.json": ('{"token": "%s"}' % token).encode("utf-16"),
                  "staged-token": (hex_key * 2 + hex_key[:16] + "\n").encode(),
                  **{name: (probes["studio token"] + "\n").encode() for name in latin}}
        for name, data in staged.items():
            with open(os.path.join(d, name) if isinstance(name, str) else name, "wb") as fh:
                fh.write(data)
        named = "kbox_token_%s.json" % plain
        with open(os.path.join(d, named), "w") as fh:
            fh.write("{}\n")
        os.symlink(probes["studio token"], os.path.join(d, "link"))     # a symlink whose target is a token
        run(git + ["add", "staged.txt", "staged16.json", "staged-token", *latin, "big.dat", "huge-token",
                   "staged-cjk.txt", named, "link", "array.u16"], check=True)
        os.unlink(os.path.join(d, named))
        os.unlink(os.path.join(d, "link"))
        os.symlink("safe-target", os.path.join(d, "link"))
        for name in ("big.dat", "huge-token", "array.u16"):
            with open(os.path.join(d, name), "a") as fh:
                fh.write("changed\n")
        for name in staged:
            with open(os.path.join(d, name) if isinstance(name, str) else name, "w") as fh:
                fh.write("clean now\n")
        for key in ("color.ui", "color.grep"):        # colour forced even into a pipe must not hide a match
            run(git + ["config", key, "always"], check=True)
        got = scan()
        # failure lines name a pattern by the selftest's own name for it, and count lines, never quoting a record
        names = sorted(x.rsplit(": ", 1)[1] for x in got if x.startswith("p.txt:"))
        if names != sorted(probes):
            bad.append("git grep stage found %d findings in p.txt for %d probes; it misses %s"
                       % (len(names), len(probes), sorted(set(probes) - set(names))))
        for what, prefix in (("a binary file", "b.bin:"), ("a file named for a token", "agent-token:"),
                             ("a UTF-16 file", "u16.json:"), ("a big file named for a token", "big-token:1: "),
                             ("a token in a file name", "<redacted>:0:"), ("big-endian UTF-16", "u16be.txt:"),
                             ("hex in a UTF-16 file named for a token", "pull-token:1:"),
                             ("UTF-16 that starts with a non-ASCII character", "cafe16.txt:"),
                             ("UTF-16 with CJK in its first bytes", "kanji16.txt:"),
                             ("UTF-16 that starts with é nine times", "e16.txt:"),
                             ("UTF-16 whose first line is a CJK comment", "cn16.txt:"),
                             ("a staged secret cleaned in the working tree", "staged.txt (staged):1: studio token"),
                             ("a staged UTF-16 file", "staged16.json (staged):1: "),
                             ("a staged file named for a token", "staged-token (staged):1: "),
                             ("staged UTF-16 that starts with CJK", "staged-cjk.txt (staged):"),
                             ("a staged file named for a token, deleted", "<redacted> (staged):0: "),
                             ("a staged symlink whose target is a token", "link (staged):1: studio token")):
            if not any(x.startswith(prefix) for x in got):
                bad.append("the tree scan misses %s" % what)
        if latin and not any(x.startswith("st�ged.txt (staged):1: studio token") for x in got):
            bad.append("the tree scan misses a staged file whose name is not UTF-8")
        if any(x.startswith("staged.txt:") for x in got):
            bad.append("the tree scan reads the staged copy as the working one")
        if any(x.startswith("hist.u16") for x in got):
            bad.append("the tree scan reads a raw array of small numbers as UTF-16")
        want = ["1", "2", "3", "4", "5", "6", "7"]
        if sorted({x.split(":")[1] for x in got if x.startswith("u.txt:")}) != want:
            bad.append("git grep misses a password with its user or a token in a path: lines %s of u.txt"
                       % [n for n in want if not any(x.startswith("u.txt:%s: " % n) for x in got)])
        # a submodule whose checkout moved: its index entry is a commit, which has no blob to read
        sub_repo = os.path.join(d, "sub")
        run(["git", "init", "-q", sub_repo], check=True)
        run(["git", "-C", sub_repo, "-c", "user.name=s", "-c", "user.email=s@invalid", "commit", "-q",
             "--allow-empty", "-m", "s"], check=True)
        other = run(["git", "-C", sub_repo, "-c", "user.name=s", "-c", "user.email=s@invalid", "commit-tree",
                     "4b825dc642cb6eb9a060e54bf8d69288fbee4904", "-m", "t"], capture_output=True, text=True).stdout.strip()
        run(git + ["update-index", "--add", "--cacheinfo", "160000,%s,sub" % other], check=True)
        try:
            scan()
        except SystemExit:
            bad.append("a submodule whose checkout moved refuses the tree scan")
        run(git + ["update-index", "--force-remove", "sub"], check=True)
        shutil.rmtree(sub_repo)
        # line-ending conversion's warnings on git's stderr must not refuse a clean tree
        run(git + ["config", "core.autocrlf", "true"], check=True)
        with open(os.path.join(d, "notes.md"), "a") as fh:
            fh.write("one more line\n")
        try:
            scan()
        except SystemExit:
            bad.append("a CRLF warning refuses the tree scan")
        run(git + ["config", "core.autocrlf", "false"], check=True)
        capped = scan(cap=4096)                 # a file it cannot read whole is a finding, never a pass
        if "big-token:0: %s" % UNREAD not in capped:
            bad.append("the tree scan passes a file named for a token that is too large to read whole")
        if any(x.startswith(("hist.u16", "array.u16")) for x in capped):
            bad.append("the tree scan reads a raw array of small numbers as UTF-16 too large to read")
        if any(x.startswith("big.dat") for x in capped):
            bad.append("the tree scan reads a large staged file whole that git grep reads")
        if "huge-token (staged):0: %s" % UNREAD not in capped:
            bad.append("the tree scan passes a staged file named for a token that is too large to read whole")
        if any(x.startswith("code.py:") for x in got):
            bad.append("the tree scan reads a method call on a value as a secret")
        if any(x.startswith("token_sha256.txt:") for x in got):
            bad.append("the tree scan reads a digest file as a token file")
        if any(token[:12] in x for x in got) or not any(x.endswith("<redacted>:1: GitHub token") for x in got):
            bad.append("the tree scan prints a token that only a file name holds")
        if any(split[i:i + 10] in x for x in got for i in (0, 11, 22, 33)) or any(plain[:8] in x for x in got):
            bad.append("the tree scan prints a token whose runs are short in a file name")
        want = ["1", "2", "3", "4", "5", "6"]
        if sorted({x.split(":")[1] for x in got if x.startswith("adj.txt:")}) != want:
            bad.append("the tree scan loses a secret right behind a turned-down assignment: lines %s of adj.txt"
                       % [n for n in want if not any(x.startswith("adj.txt:%s: " % n) for x in got)])
        if os.geteuid() != 0:          # root reads a mode-000 file, so only another user can test this
            os.chmod(os.path.join(d, "notes.md"), 0)       # git grep reports it and may still exit 1
            try:
                scan()
                bad.append("an unreadable file passes the tree scan")
            except SystemExit:
                pass
            os.chmod(os.path.join(d, "notes.md"), 0o600)
        # the root commit, with a config that hides it from plain `git log -p`, and a textconv that
        # empties a file's diff; the probes and files then go
        run(git + ["config", "log.showRoot", "false"], check=True)
        run(git + ["config", "diff.hide.textconv", "sed s/./x/g"], check=True)
        with open(os.path.join(d, ".git", "info", "attributes"), "w") as fh:
            fh.write("*.txt diff=hide\n")
        run(git + ["commit", "-q", "-m", "plant"], check=True)
        run(git + ["rm", "-q", "-f", "p.txt", "b.bin", "agent-token", "notes.md", "report-%s.txt" % token,
                   "u16.json", "u16be.txt", "pull-token", "staged.txt", "staged16.json", "staged-token",
                   *latin, "u.txt", "cafe16.txt", "kanji16.txt", "e16.txt", "cn16.txt", "hist.u16", "staged-cjk.txt",
                   named, "array.u16",
                   "link",
                   "big.dat", "huge-token", "big-token", "token_sha256.txt",
                   "agent_token_%s.json" % plain,
                   "report-%s.txt" % split, "id=%s.md" % split, cut, "adj.txt", "code.py"], check=True,
            stderr=subprocess.DEVNULL)      # git's error line would name a planted token's file

        run(git + ["commit", "-q", "-m", "remove"], check=True)
        if scan():
            bad.append("the tree scan still finds a removed file")
        got = sorted({x.rsplit(": ", 1)[1] for x in scan_history()})
        if got != sorted(probes):
            bad.append("the history scan found %d pattern names for %d probes; it misses %s"
                       % (len(got), len(probes), sorted(set(probes) - set(got))))
        # places a plain `git log -p` misses: a merge's conflict resolution, a binary file, a content line
        # that begins with ++, a file named for a token, a commit's message and a tag's message
        secret = probes[ASSIGNMENT_NAME]

        def commit(path, data, message, *extra):
            with open(os.path.join(d, path), "wb") as fh:
                fh.write(data)
            run(git + ["add", path], check=True)
            run(git + ["commit", "-q", "-m", message, *extra], check=True)
            return run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout[:12]

        commit("m.txt", b"base\n", "base")
        run(git + ["checkout", "-q", "-b", "side"], check=True)
        commit("m.txt", b"side\n", "side")
        run(git + ["checkout", "-q", "main"], check=True)
        commit("m.txt", b"main\n", "main")
        run(git + ["merge", "-q", "side"], capture_output=True)       # conflicts, by design
        merge = commit("m.txt", (secret + "\n").encode(), "resolve")
        binary_file = commit("b.bin", b"\0" + secret.encode() + b"\n", "binary")
        plus = commit("p2.txt", ("++" + secret + "\n").encode(), "plus")
        named = commit("kbox-bundle-token", (hex_key * 2 + hex_key[:16] + "\n").encode(), "token file")
        message = commit("m.txt", b"clean\n", "rotate " + probes["GitHub token"])
        run(git + ["tag", "-a", "v1", "-m", "notes " + probes["GitHub token"]], check=True)
        tag = run(git + ["rev-parse", "v1"], capture_output=True, text=True).stdout[:12]
        commit("notes", (plain + "\n").encode(), "a lone value under a plain name")
        run(git + ["mv", "notes", "agent-token"], check=True)
        run(git + ["commit", "-q", "-m", "renamed"], check=True)
        renamed = run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout[:12]
        run(git + ["rm", "-q", "agent-token"], check=True)
        run(git + ["commit", "-q", "-m", "gone"], check=True)
        run(git + ["tag", "-a", "inner", "-m", "inner " + probes["Slack token"]], check=True)
        inner = run(git + ["rev-parse", "inner"], capture_output=True, text=True).stdout[:12]
        run(git + ["-c", "advice.nestedTag=false", "tag", "-a", "outer", "-m", "outer", "inner"], check=True)
        run(git + ["tag", "-d", "inner"], check=True, capture_output=True)
        run(git + ["update-ref", "refs/archive/old", "outer"], check=True)
        run(git + ["tag", "-d", "outer"], check=True, capture_output=True)
        blob = run(git + ["hash-object", "-w", "--stdin"], input="GW_PREFIX=%s\n" % hex_key,
                   capture_output=True, text=True).stdout.strip()
        run(git + ["tag", "blobtag", blob], check=True)
        # UTF-16 text; and random binary data whose NULs, stripped, would spell an assignment, which is
        # not UTF-16 and so is read only as it is (the pickle of the history scan of 2026-11-14)
        wide = commit("w.txt", ('{"token": "%s"}\n' % token).encode("utf-16"), "wide")
        cjk = commit("cjk.txt", ('KBOX_MCP_TOKEN="%s" // ' % token + "漢字" * 5 + "\n").encode("utf-16-le"), "cjk")
        mostly_cjk = commit("doc16.txt", ("intro\n" + "漢字" * 48 + " TOKEN=%s\n" % token).encode("utf-16"),
                            "a later line mostly CJK")
        big_endian = commit("be.txt", ('{"token": "%s"}\n' % token).encode("utf-16-be"), "big-endian")
        noise = b"".join(bytes([c]) + (b"\0" if i % 3 == 0 else b"") for i, c in enumerate(("token=" + token).encode()))
        pickle = commit("floors.pkl", b"\x80\x04\x95" + noise + b"\n", "binary noise")
        # a tree that only a ref names, holding a file named for a token
        lone = run(git + ["hash-object", "-w", "--stdin"], input=hex_key * 2 + hex_key[:16] + "\n",
                   capture_output=True, text=True).stdout.strip()
        tree = run(git + ["mktree"], input="100644 blob %s\ta.txt\n100644 blob %s\tkbox-bundle-token\n" % (lone, lone),
                   capture_output=True, text=True).stdout.strip()
        run(git + ["update-ref", "refs/keep/tree", tree], check=True)
        empty = run(git + ["hash-object", "-w", "--stdin"], input="{}\n", capture_output=True, text=True).stdout.strip()
        named_tree = run(git + ["mktree"], input="100644 blob %s\tagent_token_%s.json\n" % (empty, plain),
                         capture_output=True, text=True).stdout.strip()
        run(git + ["update-ref", "refs/keep/named", named_tree], check=True)
        # a line longer than a piece, with a secret across the cut, which only the carry between pieces finds
        long_line = commit("long.txt", ("x" * 4080 + " KBOX_MCP_TOKEN=" + token + " " + "y" * 200 + "\n").encode(), "long")
        run(git + ["config", "i18n.logOutputEncoding", "UTF-16LE"], check=True)
        seen = {x.rsplit(": ", 1)[0] for x in scan_history(piece=4096)}
        if pickle in seen:
            bad.append("the history scan reads random binary data with its NULs stripped")
        if cjk not in seen:
            bad.append("the history scan misses UTF-16 text with CJK characters in it")
        if mostly_cjk not in seen:
            bad.append("the history scan misses a UTF-16 line that is mostly CJK")
        if big_endian not in seen:
            bad.append("the history scan misses big-endian UTF-16 with no byte-order mark")
        big = run(git + ["hash-object", "-w", "--stdin"], input="x" * 5000, capture_output=True, text=True).stdout.strip()
        run(git + ["tag", "bigblob", big], check=True)
        if "blob %s: %s" % (big[:12], UNREAD) not in scan_history(cap=4096):
            bad.append("the history scan passes a tagged blob too large to read whole")
        run(git + ["tag", "-d", "bigblob"], check=True, capture_output=True)
        for what, key in (("a merge's resolution", merge), ("a binary file", binary_file), ("a ++ line", plus),
                          ("a file named for a token", named), ("a commit's message", message),
                          ("a tag's message", "tag " + tag), ("a value renamed into a token file", renamed),
                          ("a tag behind a tag outside refs/tags", "tag " + inner), ("a tagged blob", "blob " + blob[:12]),
                          ("UTF-16 text", wide), ("a tree only a ref names", "tree " + tree[:12]),
                          ("a token in the name of a tree's file", "tree " + named_tree[:12]),
                          ("a secret across the cut between pieces", long_line)):
            if key not in seen:
                bad.append("the history scan misses %s" % what)
        # each git the scans run refuses when it fails: a stand-in git fails the one subcommand named in FAIL,
        # unless an argument equals SPARE (cat-file's size call, so the call that reads the object fails alone)
        fake = os.path.join(d, ".git", "failing-git")
        with open(fake, "w") as fh:
            fh.write('#!/bin/sh\nhit=0\nneed=0\n[ -z "$NEED" ] && need=1\nfor a; do [ "$a" = "$FAIL" ] && hit=1; '
                     '[ "$a" = "$NEED" ] && need=1; [ -n "$SPARE" ] && [ "$a" = "$SPARE" ] && exec git "$@"; done\n'
                     '[ $hit = 1 ] && [ $need = 1 ] && exit 128\nexec git "$@"\n')
        os.chmod(fake, 0o755)
        # a working copy that differs, so the staged pass runs its own git
        with open(os.path.join(d, "m.txt"), "a") as fh:
            fh.write("dirty\n")
        for sub_command, history, spare, need in (
                ("grep", False, "", ""), ("diff", False, "", ""), ("ls-files", False, "", ""),
                ("ls-files", False, "", "-s"), ("cat-file", False, "", "--batch"), ("rev-parse", True, "", ""),
                ("log", True, "", ""), ("for-each-ref", True, "", ""), ("cat-file", True, "", ""),
                ("cat-file", True, "-s", ""), ("ls-tree", True, "", "")):
            failing = dict(env, FAIL=sub_command, SPARE=spare, NEED=need)
            what = "a failing git %s%s" % (sub_command, " (its read)" if spare else " " + need)
            try:
                if history:
                    judge.scan_history(d, git=fake, env=failing)
                else:
                    judge.scan(d, git=fake, env=failing)
                bad.append("%s passes the %s" % (what, "scan_history" if history else "scan"))
            except SystemExit as e:
                # only git's own refusal counts: a usage error or a panic of the binary is no proof
                if e.code != REFUSED[3][1]:
                    bad.append("%s refuses for another reason than git's failure" % what)
        for cut_name in ("shallow", "info/grafts"):
            path = os.path.join(d, ".git", *cut_name.split("/"))
            with open(path, "w") as fh:
                fh.write(run(git + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout)
            label = "shallow" if cut_name == "shallow" else "grafted"
            try:
                scan_history()
                bad.append("a %s clone's history passes" % label)
            except SystemExit as e:
                if e.code != REFUSED[4][1]:
                    bad.append("a %s clone's history refuses for another reason" % label)
            os.unlink(path)
    return bad


def _smoke_case():
    """(text, its redaction): a fixed text with one made-up token, which the release install and the checks after a land
    redact through the binary to prove the scrub works end to end (`--smoke`)."""
    plain = _cases()[1]
    return "smoke: KBOX_MCP_" + "TOKEN=" + plain + " end", "smoke: KBOX_MCP_" + "TOKEN=<redacted> end"


def main(argv):
    if argv not in ([], ["--history"], ["--selftest"], ["--smoke"]):
        print("usage: secret_lint.py [--history | --selftest | --smoke]", file=sys.stderr)
        return 2
    if argv == ["--selftest"]:
        return selftest()
    if argv == ["--smoke"]:
        text, want = _smoke_case()
        ok = redact(text) == want
        print("secret_lint: smoke %s" % ("ok" if ok else "failed: redact did not give the expected text"))
        return 0 if ok else 1
    out = scan_history(ROOT) if argv == ["--history"] else scan(ROOT)
    for line in out:
        print(line)
    print("secret_lint: %s" % ("%d credential-shaped string(s); remove each and rotate it" % len(out)
                               if out else "ok"))
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
