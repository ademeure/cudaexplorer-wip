"""Security checks before executing cached ATen Python modules."""
from __future__ import annotations

import os
from pathlib import Path
import stat

import pytest


def _evil(path: Path, marker: Path) -> Path:
    """An ATen file that, when executed, leaves ``marker`` behind."""
    path.write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\nVALUE = 2\n")
    return path


def _private_cache(tmp_path: Path) -> tuple[Path, Path]:
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    good = cache / "aten_ok.py"
    good.write_text("VALUE = 1\n")
    os.chmod(good, 0o600)
    return cache, good


def test_refuses_world_writable_aten_file(tmp_path: Path, capture_state) -> None:
    marker = tmp_path / "pwned.txt"
    bad = _evil(tmp_path / "aten_bad.py", marker)
    os.chmod(bad, 0o666)
    with pytest.raises(PermissionError, match="world-writable"):
        capture_state._load_aten_module(bad)
    assert not marker.exists()


def test_refuses_escaping_symlink_aten_file(tmp_path: Path, capture_state) -> None:
    outside = tmp_path / "outside"
    cache = tmp_path / "cache"
    outside.mkdir()
    cache.mkdir()
    marker = tmp_path / "escaped.txt"
    link = cache / "aten_link.py"
    link.symlink_to(_evil(outside / "evil.py", marker))
    with pytest.raises(PermissionError, match="outside cache dir"):
        capture_state._load_aten_module(link)
    assert not marker.exists()


def test_allows_user_owned_private_aten_file(tmp_path: Path, capture_state) -> None:
    _cache, good = _private_cache(tmp_path)
    mod = capture_state._load_aten_module(good)
    assert mod is not None and mod.VALUE == 1


def test_executes_the_file_it_checked_not_one_swapped_in_after(tmp_path: Path, monkeypatch,
                                                                capture_state) -> None:
    """An attacker who can rename into the cache swaps the file between the check and the read.
    The loader must read the very file it checked, so the swap cannot change what runs."""
    _cache, good = _private_cache(tmp_path)
    marker = tmp_path / "swapped.txt"
    evil = _evil(tmp_path / "cache" / "evil.py", marker)
    os.chmod(evil, 0o666)
    swapped = []

    def swap():
        if not swapped:
            swapped.append(True)
            os.replace(evil, good)

    real_open, real_read_text = os.open, Path.read_text

    def open_then_swap(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if os.path.basename(os.fsdecode(path)) == good.name:
            swap()
        return fd

    def swap_then_read(self, *args, **kwargs):
        if self == good:
            swap()
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_then_swap)
    monkeypatch.setattr(Path, "read_text", swap_then_read)
    mod = capture_state._load_aten_module(good)
    assert swapped and not marker.exists()
    assert mod is not None and mod.VALUE == 1


def test_refuses_a_cache_dir_anyone_may_write_without_the_sticky_bit(tmp_path: Path,
                                                                   capture_state) -> None:
    cache, good = _private_cache(tmp_path)
    os.chmod(cache, 0o777)
    with pytest.raises(PermissionError, match="directory"):
        capture_state._load_aten_module(good)
    os.chmod(cache, 0o1777)          # like /tmp: nobody may rename or remove another's file
    assert capture_state._load_aten_module(good).VALUE == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="a root-owned directory is trusted, so run as a user")
def test_refuses_a_cache_dir_another_user_owns(tmp_path: Path, monkeypatch, capture_state) -> None:
    _cache, good = _private_cache(tmp_path)
    me = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: me + 1)
    with pytest.raises(PermissionError, match="directory"):
        capture_state._load_aten_module(good)


@pytest.mark.skipif(os.geteuid() == 0, reason="needs a cache owned by a user who is not root")
def test_root_refuses_a_users_cache_too(tmp_path: Path, monkeypatch, capture_state) -> None:
    """Root running with its working directory in a user's folder must not run that user's code."""
    marker = tmp_path / "as-root.txt"
    cache, _good = _private_cache(tmp_path)
    planted = _evil(cache / "aten_planted.py", marker)
    os.chmod(planted, 0o644)
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    with pytest.raises(PermissionError, match="another user"):
        capture_state._load_aten_module(planted)
    assert not marker.exists()


def _as_group(monkeypatch, *, shared: bool) -> None:
    """Make every group-write bit count as a shared group's, or as this user's private group's,
    whoever runs the test (root, a user with no passwd entry, a user in a shared primary group)."""
    from torch_graph import _utils

    monkeypatch.setattr(_utils, "_is_shared_group_writable",
                        lambda fd, st, euid: shared and bool(st.st_mode & stat.S_IWGRP))


def test_shared_group_writable_aten_file_and_dir_refused(tmp_path: Path, monkeypatch, capture_state) -> None:
    from torch_graph import standalone

    cache, good = _private_cache(tmp_path)
    _as_group(monkeypatch, shared=True)
    os.chmod(good, 0o664)
    for load in (capture_state._load_aten_module, standalone._load_aten_module):
        with pytest.raises(PermissionError, match=r"group-writable aten cache file: .*chmod g-w"):
            load(good)

    os.chmod(good, 0o600)
    os.chmod(cache, 0o775)
    for load in (capture_state._load_aten_module, standalone._load_aten_module):
        with pytest.raises(PermissionError, match=r"group-writable directory: .*chmod g-w"):
            load(good)
    os.chmod(cache, 0o1775)          # sticky: a group member cannot swap this user's file
    assert capture_state._load_aten_module(good).VALUE == 1

    _as_group(monkeypatch, shared=False)          # the same bits in this user's private group load
    os.chmod(cache, 0o775)
    os.chmod(good, 0o664)
    assert capture_state._load_aten_module(good).VALUE == 1


def test_which_group_write_bits_count_as_shared(monkeypatch) -> None:
    """Group write is private only in the user's own primary group, named after the user, with no
    other listed member and no POSIX ACL; root and an unknown user get no exception."""
    import grp
    import pwd
    from types import SimpleNamespace

    from torch_graph import _utils

    st = SimpleNamespace(st_mode=stat.S_IFREG | 0o664, st_gid=4242)
    members: list[str] = []
    monkeypatch.setattr(os, "getegid", lambda: 4242)
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_name="ann", pw_gid=4242))
    monkeypatch.setattr(grp, "getgrgid", lambda gid: SimpleNamespace(gr_name="ann", gr_mem=members))
    acl = [False]
    monkeypatch.setattr(_utils, "_has_posix_acl", lambda fd: acl[0])

    def shared(mode=st.st_mode, gid=4242, euid=1000) -> bool:
        return _utils._is_shared_group_writable(-1, SimpleNamespace(st_mode=mode, st_gid=gid), euid)

    assert not shared()                                    # ann's private group
    assert not shared(mode=st.st_mode & ~stat.S_IWGRP, gid=7)       # no group-write bit at all
    assert shared(euid=0)                                  # root
    assert shared(gid=7)                                   # not her primary group
    members.append("bob")
    assert shared()                                        # another listed member
    members[:] = ["ann"]
    assert not shared()
    acl[0] = True
    assert shared()                                        # an ACL: the bits are its mask
    acl[0] = False
    monkeypatch.setattr(grp, "getgrgid", lambda gid: SimpleNamespace(gr_name="staff", gr_mem=[]))
    assert shared()                                        # a group that is not named after her

    def unknown(uid):
        raise KeyError(uid)
    monkeypatch.setattr(pwd, "getpwuid", unknown)
    assert shared()                                        # no passwd entry


def test_an_acl_is_read_from_the_extended_attributes(monkeypatch) -> None:
    import errno

    from torch_graph import _utils

    answer: list = [["user.note"]]

    def listxattr(fd):
        if isinstance(answer[0], OSError):
            raise answer[0]
        return answer[0]
    monkeypatch.setattr(os, "listxattr", listxattr, raising=False)
    assert _utils._has_posix_acl(3) is False
    answer[0] = ["user.note", "system.posix_acl_access"]
    assert _utils._has_posix_acl(3) is True
    answer[0] = OSError(errno.ENOTSUP, "no extended attributes on this filesystem")
    assert _utils._has_posix_acl(3) is False
    answer[0] = OSError(errno.EIO, "could not read them")       # not an answer, so not a pass
    assert _utils._has_posix_acl(3) is True


def test_a_cache_file_written_under_umask_002_loads_in_a_shared_group(tmp_path: Path, monkeypatch,
                                                                      capture_state) -> None:
    """What torch_graph writes into its cache loads again whatever the umask and the group."""
    import torch
    from torch_graph.export import capture_aten_graphs, export_aten_program

    _, capture = capture_aten_graphs(torch.nn.Linear(4, 4), torch.randn(2, 4), loss_fn=lambda o: o.sum())
    cache = tmp_path / "cache"
    aten = cache / "fresh_aten.py"
    old_umask = os.umask(0o002)
    try:
        cache.mkdir(mode=0o700)          # as the capture makes its cache directory
        export_aten_program(capture, str(aten), include_test_harness=False, skip_pt=True,
                            skip_weight_stubs=True)          # as the capture writes its cache file
    finally:
        os.umask(old_umask)
    _as_group(monkeypatch, shared=True)
    assert callable(capture_state._load_aten_module(aten).forward)


def test_standalone_load_aten_module_uses_security_checks(tmp_path: Path, capture_state) -> None:
    from torch_graph import standalone

    cache, good = _private_cache(tmp_path)
    mod = standalone._load_aten_module(good)
    assert mod.VALUE == 1

    marker = tmp_path / "standalone_pwned.txt"
    evil = _evil(cache / "evil_sa.py", marker)
    os.chmod(evil, 0o666)
    with pytest.raises(PermissionError, match="world-writable"):
        standalone._load_aten_module(evil)
    assert not marker.exists()

    outside = tmp_path / "outside_sa"
    outside.mkdir()
    link = cache / "link_sa.py"
    link.symlink_to(_evil(outside / "evil.py", marker))
    with pytest.raises(PermissionError, match="outside cache dir"):
        standalone._load_aten_module(link)
    assert not marker.exists()
