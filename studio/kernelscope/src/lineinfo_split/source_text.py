"""A project file's text, taken only when the file is UTF-8.

KernelScope keeps a project file as text: the artifact's ``orig_source`` is what a rebuild, a
checkout, a share or a side compile later writes back to disk and compiles. A file that is not
UTF-8 could only be kept with its unreadable bytes replaced (U+FFFD), and a compile of that text is
a different program when such a byte sits in a string literal. A person's text is never altered,
so a build refuses such a file by name, with the line and byte offset of its first unreadable
byte, rather than
store replaced text. Both phases refuse: phase B's split (splitter.prepare_tree_split) and phase
A's read of the files it shows (pipeline._build_artifact_unsplit, pipeline._unsplit_file_set).
"""
from __future__ import annotations

import codecs
import os
from typing import Callable, Iterable, Optional, Sequence

CODE = "source_not_utf8"


class SourceNotUtf8(ValueError):
    """A named refusal (code ``source_not_utf8``): a project file is not UTF-8 text. A ValueError,
    so every build path that answers a ValueError with its words answers this one too."""
    code = CODE

    def __init__(self, path: str, line: int, offset: int, byte: int):
        self.path, self.line, self.offset, self.byte = path, line, offset, byte
        # the sentence that names the file and its byte, which a reader that builds nothing (the file
        # watch) words its own way after
        self.where = (f"{path} is not UTF-8 text: its first byte that UTF-8 cannot read is 0x{byte:02x}, "
                      f"on line {line} at byte offset {offset} of the file")
        super().__init__(
            f"{self.where}. CUDA Explorer keeps your source as text and will not change it to store it, "
            "so it built nothing. Save the file as UTF-8 and build again.")

    def __reduce__(self):
        # its four fields, so a refusal crosses a process boundary (a pool worker, a forked build) as
        # itself: the default would call __init__ with the message alone
        return type(self), (self.path, self.line, self.offset, self.byte)

    def reply_fields(self) -> dict:
        return {"code": self.code, "file": self.path, "line": self.line, "offset": self.offset,
                "hint": "save the file as UTF-8 (most editors offer it under Save with Encoding), "
                        "then build again"}


def utf8_text(data: bytes, path: str) -> str:
    """``data`` decoded as UTF-8, or :class:`SourceNotUtf8` naming ``path`` (as the person knows
    it, relative to the project), and the line, the byte offset from the file's start (0-based)
    and the value of the first byte UTF-8 cannot read."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise SourceNotUtf8(path, _line_of(data, e.start), e.start, data[e.start]) from None


def cut_short(data: bytes) -> bool:
    """Whether ``data``, which is not UTF-8, would be UTF-8 but for one character its end cuts
    short. A read of a file caught between two writes of one save looks like this; a byte UTF-8
    can never read does not."""
    try:
        codecs.getincrementaldecoder("utf-8")().decode(data, final=False)
    except UnicodeDecodeError:
        return False
    return True


def _line_of(data: bytes, offset: int) -> int:
    """The 1-based line of byte ``offset``, with CR, LF and CRLF each one line end, as an editor
    counts them."""
    before = data[:offset]
    return before.count(b"\n") + before.count(b"\r") - before.count(b"\r\n") + 1


def read_text(path: str, shown: str) -> str:
    """The file at ``path`` as ``open(path)`` in text mode reads it (newlines translated), or
    :class:`SourceNotUtf8` naming it ``shown``."""
    with open(path, "rb") as f:
        text = utf8_text(f.read(), shown)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def refuse_if_not_utf8(path: str, shown: str) -> None:
    """Raise :class:`SourceNotUtf8` naming ``shown`` when the file at ``path`` is not UTF-8, the
    check a verb or op runs before it parses or compiles a source. A path that is no regular file
    or cannot be read raises nothing: that stays the caller's own to report, in its own words."""
    try:
        if os.path.isfile(path):
            read_text(path, shown)
    except OSError:
        pass


class ChangedDuringBuild(ValueError):
    """A named refusal (code ``source_changed``): a project file changed while a compile read it, so
    what the check read of it may not be what the compiler read. A ValueError, as SourceNotUtf8 is."""
    code = "source_changed"

    def __init__(self, path: str):
        self.path = path
        super().__init__(
            f"{path} changed while the build read it, so CUDA Explorer cannot tell whether the bytes it "
            "checked are the ones the compiler read, and it built nothing. Build again.")

    def __reduce__(self):
        return type(self), (self.path,)

    def reply_fields(self) -> dict:
        return {"code": self.code, "file": self.path, "hint": "build again once the file is saved"}


def refuse_files_under(root: str, inclusions, search_dirs: Sequence[str] = (), skip: Iterable[str] = (),
                       canon: Optional[Callable[[str], str]] = None, since_ns: Optional[int] = None) -> None:
    """Raise :class:`SourceNotUtf8` for the first file under the person's project ``root`` that the
    person's own include reached and that is not UTF-8, named relative to ``root``. ``inclusions`` are
    include_origin.Inclusion rows, ``search_dirs`` the compile's header-search directories in the order
    it searches them (include_origin.header_search_dirs), and ``skip`` lists real paths a caller checks
    in its own words.

    The refusal exists because KernelScope decodes, rewrites or stores the person's own source; a file
    only nvcc reads loses nothing (the owner's ruling on the reported case and the reported case). So a file outside ``root``,
    the toolkit's or a library's, is never refused, and neither is a file under ``root`` that the
    compile found only through a header-search directory that is a strict subdirectory of ``root``,
    such as ``-I third_party/lib``: it compiles with its own bytes. A file is the person's, and is
    refused, when some inclusion found it in a directory that is not in such a search directory:
    beside an including file of the person's, or through an ``-I`` that is ``root`` itself or lies
    above it. A library's own relative include is found beside its including file, which lies in the
    library's search directory, so it stays exempt. Where an inclusion was found comes from
    include_origin.found_in: the directory its path names less the directive's name, or, when the
    directive cannot be read (``#include MACRO``), every directory whose search could have found the
    file. The file is exempt only when every one of them is exempt, so a person's macro include that
    could resolve through the project root is refused. A library's own macro include stays exempt: one
    whose including file lies in an exempt directory, of a file in that same directory, which an exempt
    directory could have found, though the project root's search, when the project root is searched
    too, could have found it as well.
    An inclusion the preprocessor skips because the file's include guard already holds is never
    listed, so a file a library included first and the person's source again by a relative path is
    exempt too.

    ``canon`` maps a real path to the one it stands for: a private copy of a directory (a trace's
    ``source_tree.*``) to that directory, so a file read from a copy of the project is the project's
    and is named as such; the bytes checked are the copy's, which the compiler read. ``since_ns``: when
    the compile that read the files started (time.time_ns, less the file system's clock tick); a file
    of the person's whose status changed since then (st_ctime_ns, which no utime call can set back)
    raises :class:`ChangedDuringBuild`, because its bytes now may not be the ones the compiler read. A
    file read from a private copy is exempt from that, since only its own request writes the copy, and
    it did so before the compile began. The status time binds the check only on a file system whose
    clock is this machine's: a network file system stamps by its server's clock. A file that cannot be
    read is not this check's to name: its reader reports it."""
    from . import include_origin
    same = canon or (lambda p: p)
    prefix = root.rstrip(os.sep) + os.sep
    exempt = [d for d in dict.fromkeys(same(os.path.realpath(d)) for d in search_dirs) if d.startswith(prefix)]

    def in_exempt(path: str) -> bool:
        return any(path == d or path.startswith(d + os.sep) for d in exempt)

    skipped = set(skip)
    mine: dict = {}            # each file under root (as read) -> [its name under root, whether it is the person's]
    for inc in inclusions:
        real = os.path.realpath(inc.spelled)
        shown = same(real)
        if real in skipped or not shown.startswith(prefix):
            continue
        dirs, simulated = include_origin.found_in(inc, search_dirs)
        where = [same(d) for d in dirs]
        own = not where or not all(in_exempt(d) for d in where)
        if own and simulated and where and any(in_exempt(d) for d in where) and inc.includer:
            # a library's own include, of a file in the library's own directory, that some exempt
            # directory could have found: the project root's search could too, but the library wrote it
            includer = same(os.path.realpath(inc.includer))
            home = next((d for d in exempt if includer.startswith(d + os.sep)), None)
            own = home is None or not shown.startswith(home + os.sep)
        row = mine.setdefault(real, [shown, False])
        row[1] = row[1] or own
    for real, (shown, own) in mine.items():
        if not own or not os.path.isfile(real):
            continue
        name = os.path.relpath(shown, root)
        try:
            with open(real, "rb") as f:
                data = f.read()
            # a private copy holds what it copied before the compile began, and only its request writes it
            changed = since_ns is not None and shown == real and os.stat(real).st_ctime_ns >= since_ns
        except OSError:
            continue
        if changed:
            raise ChangedDuringBuild(name)
        utf8_text(data, name)


def file_refusal(path: str, shown: str) -> Optional[dict]:
    """A serve op's reply for the source at ``path`` when it is not UTF-8 (stage ``source``, with
    the refusal's fields, naming it ``shown``), else None. Ops that parse or compile a kernel's
    source from disk ask this first, so the person hears the file's name, line and byte, not a
    parser's UnicodeDecodeError. A read that fails is the op's own to report."""
    try:
        refuse_if_not_utf8(path, shown)
    except SourceNotUtf8 as e:
        return {"ok": False, "stage": "source", "error": str(e), **e.reply_fields()}
    return None


def refusal_fields(exc: BaseException) -> dict:
    """The fields a build's reply adds for ``exc``: a :class:`SourceNotUtf8`'s code, file, line,
    byte offset and hint, else none."""
    return exc.reply_fields() if isinstance(exc, SourceNotUtf8) else {}
