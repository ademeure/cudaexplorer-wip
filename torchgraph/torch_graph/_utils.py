"""Shared utilities for FakeTensor handling, tensor materialization, and FX
interpretation."""

from __future__ import annotations

import errno
import logging
from contextlib import ExitStack
import keyword
from threading import RLock
import os
from pathlib import Path
import re
import shlex
import stat
from typing import Any

import torch
from torch.fx import GraphModule
from torch.fx.interpreter import Interpreter


# Temporary process-wide torch bindings must share one lifetime lock. An RLock
# permits nested capture on the same thread; another capture waits for cleanup.
_capture_lock = RLock()


class _PatchScope(ExitStack):
    """Bindings and cleanups without the capture lock: for scopes running user code, where the lock
    would deadlock a thread that captures."""

    def patch(self, owner, name, value):
        original = getattr(owner, name)
        self.callback(setattr, owner, name, original)
        setattr(owner, name, value)
        return original


class _CaptureScope(_PatchScope):
    def __enter__(self):
        _capture_lock.acquire()
        self.callback(_capture_lock.release)
        self.active = True
        self.callback(setattr, self, "active", False)
        return super().__enter__()


_PRIMALS_RE = re.compile(r"^primals_(\d+)$")
_TANGENTS_RE = re.compile(r"^tangents_(\d+)$")
_MODULES_DICT_RE = re.compile(r"_modules\['([^']*)'\]")
_L_BRACKET_RE = re.compile(r"L\['([^']*)'\]")

try:
    from torch._subclasses.fake_tensor import is_fake as _torch_is_fake
except ImportError:
    _torch_is_fake = None


def is_fake(t: torch.Tensor) -> bool:
    """Check if a tensor is a FakeTensor. In PyTorch 2.10+ fakes look real (untyped_storage works,
    tolist gives symbols): call this before data_ptr, tolist, numpy or pickle."""
    if _torch_is_fake is not None:
        try:
            return _torch_is_fake(t)
        except Exception:
            pass
    if type(t).__name__ == "FakeTensor":
        return True
    if hasattr(t, "device") and t.device.type == "meta":
        return True
    if not hasattr(t, "storage"):
        return True
    if hasattr(t, "_has_symbolic_sizes_strides") and t._has_symbolic_sizes_strides:
        return True
    return False


def _count_fx_outputs(gm: Any) -> int:
    """Count output values returned by an FX graph's output node."""
    out_node = next(n for n in gm.graph.nodes if n.op == "output")
    out_arg = out_node.args[0] if out_node.args else ()
    if isinstance(out_arg, (tuple, list)):
        return len(out_arg)
    return 0 if out_arg is None else 1


_GROUP_OR_OTHER_WRITE = stat.S_IWGRP | stat.S_IWOTH


def _has_posix_acl(fd: int) -> bool:
    """Whether the open file or directory ``fd`` carries a POSIX access ACL, which Linux keeps as an
    extended attribute. With one, the mode's group bits are the ACL's mask and no longer say who
    may write. A filesystem with no extended attributes has no such ACL; any other failure to read
    them counts as having one. Other kinds of ACL, such as those of macOS and NFSv4, are not read."""
    try:
        return "system.posix_acl_access" in os.listxattr(fd)
    except AttributeError:          # not Linux: no ACL shows up as an extended attribute
        return False
    except OSError as exc:
        return exc.errno not in (errno.ENOTSUP, errno.ENODATA)


def _is_shared_group_writable(fd: int, st: os.stat_result, euid: int) -> bool:
    """Whether the group-write bit of the open file or directory ``fd`` (``st`` is its fstat) may
    let anyone but this user write it. It does not in the one layout Linux distributions themselves
    treat as private when they give a user a umask of 002 (pam_umask's ``usergroups``): the group
    is this user's own primary group, carries the user's name and lists no other member. Then every
    file and directory the user makes has the bit, and refusing it would refuse nearly all of them.
    A POSIX ACL ends the exception (_has_posix_acl), root gets none, and neither does a box whose
    user or group database does not answer. Another user whose primary group an administrator set
    to this group is not among its listed members, so that case is not seen here."""
    if not st.st_mode & stat.S_IWGRP:
        return False
    if euid == 0:
        return True
    try:
        import grp
        import pwd

        pw = pwd.getpwuid(euid)
        gr = grp.getgrgid(st.st_gid)
    except (KeyError, ImportError, OSError):
        return True
    private = (st.st_gid == pw.pw_gid == os.getegid() and gr.gr_name == pw.pw_name
               and all(member == pw.pw_name for member in gr.gr_mem))
    return not private or _has_posix_acl(fd)


def _read_safe_aten_file(path: Path) -> str:
    """The text of an ATen file about to be executed, read from the very directory and file the
    checks passed (both opened once, then checked by descriptor, so nothing swapped in between
    runs). Refused: a symlink leading out of its directory; a directory owned by a user other than
    this one or root, or one that anyone, or a group shared with another user, may write without
    the sticky bit (they could swap the file); and a file that is not regular, that anyone or such
    a group may write, or that is another user's. Root gets no exception: a root process whose
    working directory holds another user's cache would otherwise run that user's code as root.

    Group write passes only for this user's private group (_is_shared_group_writable). In a shared
    group, torch_graph still loads what it wrote itself, whatever the umask, because the capture
    makes its cache directory 0700 and export_aten_program takes group and other write off each
    ATen file it writes (_drop_group_and_other_write); a cache from an older version, or a file
    made by hand, is refused with the command that fixes it."""
    if path.is_symlink() and not path.resolve().is_relative_to(path.parent.resolve()):
        raise PermissionError(f"Refusing to exec aten cache symlink outside cache dir: {path}")
    if os.name != "posix":
        return path.read_text(encoding="utf-8")
    real = path.resolve(strict=True)
    euid = os.geteuid()
    dir_fd = os.open(real.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        st = os.fstat(dir_fd)
        if st.st_uid not in (0, euid):
            raise PermissionError(f"Refusing to exec aten cache file in a directory another user owns: {path}")
        if st.st_mode & stat.S_IWOTH and not st.st_mode & stat.S_ISVTX:
            raise PermissionError(f"Refusing to exec aten cache file in a world-writable directory: {path}")
        if _is_shared_group_writable(dir_fd, st, euid) and not st.st_mode & stat.S_ISVTX:
            raise PermissionError(
                f"Refusing to exec aten cache file in a group-writable directory: {path}. Check the "
                f"files in {real.parent}, then run `chmod g-w {shlex.quote(str(real.parent))}`.")
        fd = os.open(real.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    with open(fd, encoding="utf-8") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Refusing to exec non-regular aten cache file: {path}")
        if st.st_mode & stat.S_IWOTH:
            raise PermissionError(f"Refusing to exec world-writable aten cache file: {path}")
        if _is_shared_group_writable(fh.fileno(), st, euid):
            raise PermissionError(
                f"Refusing to exec group-writable aten cache file: {path}. Check the file, then run "
                f"`chmod g-w {shlex.quote(str(real))}`.")
        if st.st_uid != euid:
            raise PermissionError(f"Refusing to exec aten cache file not owned by current user: {path}")
        return fh.read()


def _drop_group_and_other_write(path: Path) -> None:
    """Take group and other write off the ATen file torch_graph just wrote at ``path`` when it is a
    regular file this user owns. An ATen file is code that is executed when it is loaded, so
    torch_graph leaves it writable by its owner only, whatever the umask, as ssh does with its
    keys; _read_safe_aten_file then loads it in a shared group too. A filesystem that cannot drop
    the bits alone (vfat or exfat mounted with a umask) refuses the change, and then the reader
    decides."""
    if os.name != "posix":
        return
    try:
        fd = os.open(path.resolve(), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return  # nothing was written, or the file cannot be opened to read: the reader decides
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode) and st.st_uid == os.geteuid() and st.st_mode & _GROUP_OR_OTHER_WRITE:
            try:
                os.fchmod(fd, stat.S_IMODE(st.st_mode) & ~_GROUP_OR_OTHER_WRITE)
            except OSError:
                pass  # the reader decides whether the file may run
    finally:
        os.close(fd)


def safe_docstring(text: str) -> str:
    """Escape backslashes, CRs, and double quotes so text is valid inside a Python \"\"\" docstring."""
    return text.replace("\\", "\\\\").replace("\r", "\\r").replace('"', '\\"')


def _target_device(val) -> torch.device:
    if hasattr(val, "device"):
        d = val.device
        if d.type != "meta":
            return d
    return torch.device("cpu")


def materialize_tensor(t: torch.Tensor, *, warn_fake: bool = True) -> torch.Tensor:
    """A real, picklable copy of any tensor on its device: clone, else empty+copy_, else a shaped
    randn/zeros stub (warned per tensor unless warn_fake=False)."""
    shape, dtype, device = list(t.shape), t.dtype, _target_device(t)

    if not is_fake(t):
        try:
            return t.detach().clone()
        except Exception:
            pass  # unusual subclass — try copy_ approach

    try:
        fresh = torch.empty(shape, dtype=dtype, device=device)
        with torch.no_grad():
            fresh.copy_(t.detach())
        return fresh
    except Exception:
        pass  # FakeTensor — can't copy data, fall through to random init

    if warn_fake or not is_fake(t):
        logging.warning(
            "materialize_tensor fell back to synthetic data; original tensor values "
            "could not be copied (shape=%s dtype=%s device=%s fake=%s)",
            shape, dtype, device, is_fake(t))
    if not dtype.is_floating_point:
        return torch.zeros(shape, dtype=dtype, device=device)
    try:
        return torch.randn(shape, dtype=dtype, device=device)
    except (NotImplementedError, RuntimeError):
        pass
    try:
        # fp8 / e8m0 have no randn kernels: synthesize in fp32 and cast.
        return torch.randn(shape, dtype=torch.float32, device=device).to(dtype)
    except (NotImplementedError, RuntimeError):
        # float4_e2m1fn_x2 has no cast kernels: random raw bytes (every nibble is a finite e2m1).
        return torch.randint(0, 256, shape, dtype=torch.uint8,
                             device=device).view(dtype)


def clean_self_path(path: str, keep_self: bool = True) -> str:
    """Strip or simplify L['self'] in an FX module path, and turn _modules['X'] into dotted names."""
    # Normalize _modules['X'] → X  (PyTorch <2.10 aot_autograd format)
    path = _MODULES_DICT_RE.sub(r"\1", path)
    # Clean up any resulting double dots from "._modules['X']" → ".X"
    path = path.replace("..", ".")
    if keep_self:
        # L['self'] → self, L['fn'] / L['other'] → fn / other
        path = path.replace("L['self'].", "self.").replace("L['self']", "self")
    else:
        path = path.replace("L['self'].", "").replace("L['self']", "")
    return _L_BRACKET_RE.sub(r"\1", path)


def parse_stack_trace(trace_str: str) -> tuple[str, int, str, str]:
    """Parse a stack_trace string into (file, line, code, fn_name)."""
    file = ""
    line = 0
    code = ""
    fn_name = ""

    if not trace_str:
        return file, line, code, fn_name

    for raw_line in trace_str.strip().split("\n"):
        raw_line = raw_line.strip()
        if raw_line.startswith("File "):
            parts = raw_line.split('"')
            if len(parts) >= 2:
                file = parts[1]
            if ", line " in raw_line:
                try:
                    line = int(raw_line.split(", line ")[1].split(",")[0].strip())
                except (ValueError, IndexError):
                    pass
            if ", in " in raw_line:
                fn_name = raw_line.split(", in ")[-1].strip()
        elif raw_line and not raw_line.strip("^~ "):
            continue        # Python 3.11's caret line under the code, which torch 2.14 keeps
        elif raw_line:
            code = raw_line

    return file, line, code, fn_name


def short_name(name: str) -> str:
    """Shorten FX names: primals_5 -> p5, tangents_3 -> d3."""
    if m := _PRIMALS_RE.match(name): return f"p{m.group(1)}"
    if m := _TANGENTS_RE.match(name): return f"d{m.group(1)}"
    return name


def param_slot_identifier(path: str) -> str:
    """The identifier codegen gives a param/buffer path ("0.weight" -> "p_0_weight"). One
    definition for _export_naming._sanitize_primal_names and install._build_slot_specs: drift
    makes digit paths read as user inputs."""
    s = re.sub(r"[^a-zA-Z0-9_]", "_", path).strip("_")
    if s.startswith("self_"):
        s = s[5:]
    if not s or s[0].isdigit() or keyword.iskeyword(s):
        s = f"p_{s}"
    return s


def load_h5_tensors(
    path: str,
    keys: list[str] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Load an H5 file's /tensors datasets bit-exactly through tg_opdump's decode; {} without
    /tensors."""
    import h5py
    from tg_opdump import to_torch

    try:
        import hdf5plugin  # noqa: F401  (registers Blosc2 for h5py)
    except ImportError:
        pass
    result: dict[str, torch.Tensor] = {}
    with h5py.File(path, "r") as f:
        if "tensors" not in f:
            return result
        grp = f["tensors"]
        for name in (keys if keys is not None else list(grp)):
            ds = grp[name]
            result[name] = to_torch(ds[()], dict(ds.attrs), device)
    return result


class RecordingInterpreter(Interpreter):
    """FX Interpreter that records intermediate tensors (only record_nodes when given; views
    skipped by default). All nodes still execute."""

    # Ops that are reshapes, views, or low-value plumbing — not worth recording
    _VIEW_OPS = frozenset({
        "view", "t", "transpose", "reshape", "permute", "expand",
        "contiguous", "unsqueeze", "squeeze", "getitem",
        "clone", "detach", "split", "slice", "select", "as_strided",
    })

    def __init__(
        self,
        gm: GraphModule,
        record_nodes: set[str] | None = None,
        skip_views: bool = False,
    ):
        super().__init__(gm)
        self.recorded: dict[str, torch.Tensor] = {}
        self.final_output = None
        self._record_nodes = record_nodes
        # TORCH_GRAPH_RECORD_SKIP_VIEWS=1 for callers that cannot pass skip_views; views alias their input.
        self._skip_views = skip_views or os.environ.get(
            "TORCH_GRAPH_RECORD_SKIP_VIEWS", "") == "1"
        self._rec_limit = int(os.environ.get("TORCH_GRAPH_RECORD_LIMIT_BYTES", 0))
        self._clone_limit = int(os.environ.get("TORCH_GRAPH_CLONE_LIMIT_BYTES",
                                               256 * 1024 * 1024))
        # Node names whose values the record limit dropped (see run_node).
        self.record_skipped: list[str] = []
        self._warned_view_record = False

    @staticmethod
    def _is_view_op(n) -> bool:
        target = str(n.target)
        short = target.rsplit(".", 1)[-1] if "." in target else target
        parts = target.split(".")
        for p in parts:
            if p in RecordingInterpreter._VIEW_OPS:
                return True
        return short in RecordingInterpreter._VIEW_OPS

    def run_node(self, n):
        result = super().run_node(n)
        if n.op == "output":
            self.final_output = result
        if self._record_nodes is not None and n.name not in self._record_nodes:
            return result
        if self._skip_views and n.op == "call_function" and self._is_view_op(n):
            return result

        def _store(val):
            # TORCH_GRAPH_RECORD_LIMIT_BYTES: record nothing above it (even a view pins the value: two DSV4
            # MoE layers' temporaries held >100 GiB).
            if (self._rec_limit and isinstance(val, torch.Tensor)
                    and val.numel() * val.element_size() > self._rec_limit):
                self.record_skipped.append(n.name)
                return
            # Above the clone limit, record a detached view: it drifts under later mutation, so it suits
            # forward-only capture of frozen weights (cloning a 145 GiB model OOMed), not training.
            # TORCH_GRAPH_CLONE_LIMIT_BYTES=0 restores always-clone.
            try:
                if (self._clone_limit
                        and val.numel() * val.element_size() > self._clone_limit):
                    if not self._warned_view_record:
                        self._warned_view_record = True
                        logging.getLogger(__name__).warning(
                            "recording tensors over TORCH_GRAPH_CLONE_LIMIT_BYTES"
                            " (%d) as views; they drift if mutated after capture."
                            " Set TORCH_GRAPH_CLONE_LIMIT_BYTES=0 to always"
                            " clone.", self._clone_limit)
                    self.recorded[n.name] = val.detach()
                else:
                    self.recorded[n.name] = val.clone().detach()
            except Exception:
                self.recorded[n.name] = materialize_tensor(val)

        if isinstance(result, torch.Tensor):
            _store(result)
        elif isinstance(result, (tuple, list)):
            # The first tensor represents the output; "{name}_{i}" would collide with FX names, and elements are
            # recorded through their getitem nodes.
            for elem in result:
                if isinstance(elem, torch.Tensor):
                    _store(elem)
                    break
        return result
