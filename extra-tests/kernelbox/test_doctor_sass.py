"""kbox doctor accepts any sass build that runs and lists serve, the one command every SASS edit uses."""
from kernelbox import doctor


def fake_sass(tmp_path, commands):
    path = tmp_path / "sass"
    path.write_text("#!/bin/sh\nprintf 'Usage: sass <COMMAND>\\n\\nCommands:\\n" +
                    "".join(f"  {c}\\n" for c in commands) + "'\n")
    path.chmod(0o755)
    return str(path)


def test_a_build_that_lists_serve_is_current(tmp_path):
    assert doctor._sass_stale(fake_sass(tmp_path, ["decode", "assemble", "serve"])) is None


def test_a_build_without_serve_is_stale(tmp_path):
    why = doctor._sass_stale(fake_sass(tmp_path, ["decode", "assemble"]))
    assert why and "serve" in why


def test_a_missing_build_says_it_does_not_run(tmp_path):
    assert "does not run" in doctor._sass_stale(str(tmp_path / "missing"))


def test_another_program_whose_help_mentions_a_server_is_refused(tmp_path):
    path = tmp_path / "curl"
    path.write_text("#!/bin/sh\necho 'Usage: curl [options...] <url>'\necho ' -x, --proxy  Use this proxy server'\n")
    path.chmod(0o755)
    assert doctor._sass_stale(str(path))


def test_an_override_naming_a_missing_file_is_unset_before_the_rebuild(tmp_path, monkeypatch):
    from rsi_core import paths
    for name in paths.SASS_BIN_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SASS_SERVE_BIN", str(tmp_path / "missing"))
    monkeypatch.setattr(doctor, "_main_worktree", lambda: None)  # a main checkout's build would be offered instead
    paths.clear_cache()
    check = doctor.check_sass_decoder()
    assert check.status == "FAIL"
    assert check.fix[0].startswith("unset SASS_SERVE_BIN") and "make sass-native" in check.fix[-1]
