#!/usr/bin/env python3

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from torch_graph import _install_cli


@pytest.mark.parametrize(
    "flag",
    ["--max-steps", "--verify", "--capture-batch-size"],
)
def test_install_cli_rejects_negative_counts(flag, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["torch_graph", "install", flag, "-1", "train.py"],
    )
    with pytest.raises(SystemExit) as exc:
        _install_cli.main()
    assert exc.value.code == 2
    assert "must be non-negative" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ["--static", "--dynamic"],
        ["--record-tensors", "--no-record-tensors"],
    ],
)
def test_install_cli_rejects_conflicting_modes(flags, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["torch_graph", "install", *flags, "train.py"],
    )
    with pytest.raises(SystemExit) as exc:
        _install_cli.main()
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2] / "torchgraph"


def _nanochat_repo_dir() -> Path:
    return _repo_root() / "outputs" / "repos" / "nanochat"


def _default_nanochat_base_dir() -> Path:
    override = os.environ.get("NANOCHAT_BASE_DIR")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "nanochat"


def _prepare_nanochat_base_dir(base_dir: Path) -> None:
    """Link shared tokenizer/data into an isolated base dir for smoke tests."""
    source_base = _default_nanochat_base_dir()
    tokenizer_dir = source_base / "tokenizer"
    # nanochat's data dir is base_data_climbmix.
    data_dir = source_base / "base_data_climbmix"
    if not data_dir.exists():
        data_dir = source_base / "base_data"

    if not tokenizer_dir.exists():
        pytest.skip(f"nanochat tokenizer cache not found: {tokenizer_dir}")
    if not data_dir.exists():
        pytest.skip(f"nanochat data cache not found: {data_dir}")

    base_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(tokenizer_dir, base_dir / "tokenizer", target_is_directory=True)
    os.symlink(data_dir, base_dir / data_dir.name, target_is_directory=True)


@pytest.mark.gpu
def test_nanochat_install_cli_smoke(tmp_path):
    repo_dir = _nanochat_repo_dir()
    if not (repo_dir / "nanochat" / "gpt.py").exists():
        pytest.skip("nanochat repo not found")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for nanochat CLI smoke test")

    cache_dir = tmp_path / ".torch_graph_cache"
    base_dir = tmp_path / "nanochat_base"
    _prepare_nanochat_base_dir(base_dir)

    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{_repo_root()}{os.pathsep}{pythonpath}"
        if pythonpath
        else str(_repo_root())
    )
    env["NANOCHAT_BASE_DIR"] = str(base_dir)
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")

    cmd = [
        sys.executable,
        "-m",
        "torch_graph",
        "install",
        "--graph",
        "--cache-dir",
        str(cache_dir),
        "-m",
        "scripts.base_train",
        "--run",
        "dummy",
        "--model-tag",
        "pytest_smoke",
        "--depth",
        "4",
        "--max-seq-len",
        "512",
        "--device-batch-size",
        "1",
        "--total-batch-size",
        "512",
        "--num-iterations",
        "1",
        "--eval-every",
        "1",
        "--eval-tokens",
        "1024",
        "--core-metric-every",
        "-1",
        "--sample-every",
        "-1",
        "--save-every",
        "-1",
    ]
    result = subprocess.run(
        cmd,
        cwd=repo_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = result.stdout + "\n" + result.stderr

    assert result.returncode == 0, output
    assert "Validation bpb" in output
    # A variant suffix may embed a guard-spec hash segment when dynamo value-keys
    # non-tensor args: '2a_loss_reduction_eval' or '2a_loss_reduction_2e3c37a5_eval'.
    # Accept both forms.
    assert re.search(
        r"Capturing aten for GPT variant '2a_loss_reduction_(?:[0-9a-f]+_)?eval'",
        output,
    ), output[-3000:]
    assert re.search(
        r"Capturing aten for GPT variant '2a_(?:[0-9a-f]+_)?train'",
        output,
    ), output[-3000:]

    # With higher-order ops (flex_attention with a sliding window), auto_install
    # cannot serialize the subgraph functions and falls back to eager. Then no
    # aten cache files appear, but the model still runs. Accept either outcome.
    has_hop_fallback = "higher-order ops" in output
    has_aten_cache = bool(list(cache_dir.glob("GPT_*_2a_train_aten.py")))
    assert has_aten_cache or has_hop_fallback, (
        "Expected either GPT aten cache files or higher-order ops fallback warning"
    )
    if has_aten_cache:
        assert list(cache_dir.glob("GPT_*_2a_loss_reduction_eval_aten.py"))
        assert list(cache_dir.glob("GPT_*_2a_train_aten.html"))
        # MuonAdamW uses inner @torch.compile functions (adamw_step_fused and so on),
        # so there is no monolithic optimizer aten file. _CompiledFnProxy captures
        # each inner fn on its own.
        inner_fn_files = list(cache_dir.glob("*_aten.py"))
        has_inner_fn = any(
            "step_fused" in f.name.lower() or "adamw" in f.name.lower()
            for f in inner_fn_files
            if "GPT" not in f.name and "optimizer_MuonAdamW" not in f.name
        )
        has_monolithic = bool(list(cache_dir.glob("optimizer_MuonAdamW_*_aten.py")))
        assert has_inner_fn or has_monolithic, \
            f"Expected inner fn or monolithic optimizer cache files, got: {[f.name for f in inner_fn_files]}"

    checkpoint_dir = base_dir / "base_checkpoints" / "pytest_smoke"
    assert (checkpoint_dir / "model_000001.pt").exists()
    assert (checkpoint_dir / "optim_000001_rank0.pt").exists()


# ── Where torch_graph's own flags may go ──
#
# The docs show `install train.py --dynamic` and `install train.py --verify=5`.
# Those used to be forwarded to the script verbatim, so the run "worked"
# (exit 0) with the flag ignored. torch_graph's flags now work before or
# after the target; `--` sends what follows to the script untouched; a flag
# the target might also read is refused, never guessed.

_PLAIN_SCRIPT = "import sys\nprint(sys.argv[1:])\n"
_H5_SCRIPT = (
    "import argparse\n"
    "p = argparse.ArgumentParser()\n"
    "p.add_argument('--h5', action='store_true')\n"
    "p.add_argument('--verify-every', type=int, default=0)\n"
    "print(p.parse_args())\n"
)


def _script(tmp_path, text=_PLAIN_SCRIPT, name="train.py"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _parse(argv):
    return _install_cli.parse_install_args(argv)


def test_flags_before_the_script(tmp_path):
    s = _script(tmp_path)
    args, rest = _parse(["--h5", "--verify", "5", s, "--lr", "0.1"])
    assert args.h5 and args.verify == 5 and args.script == s
    assert rest == ["--lr", "0.1"]


@pytest.mark.parametrize(
    "tail, attr, value",
    [
        (["--dynamic"], "dynamic", True),
        (["--verify=5"], "verify", 5),
        (["--verify", "5"], "verify", 5),
        (["--h5"], "h5", True),
        (["--max-steps", "3"], "max_steps", 3),
        (["--cache-dir=c1"], "cache_dir", "c1"),
    ],
)
def test_documented_flags_after_the_script_take_effect(tmp_path, tail, attr, value, capsys):
    s = _script(tmp_path)
    args, rest = _parse([s, *tail])
    assert getattr(args, attr) == value
    assert rest == []
    # taking a flag from after the script is said, not silent
    assert tail[0].split("=")[0] in capsys.readouterr().err


def test_install_flags_mixed_with_script_args(tmp_path):
    s = _script(tmp_path)
    args, rest = _parse([s, "--depth=4", "--h5", "data.bin", "--max-steps", "2"])
    assert args.h5 and args.max_steps == 2
    assert rest == ["--depth=4", "data.bin"]


def test_everything_after_double_dash_goes_to_the_script(tmp_path):
    s = _script(tmp_path)
    args, rest = _parse([s, "--h5", "--", "--verify=5", "--h5", "--"])
    assert args.h5 and args.verify == 0
    assert rest == ["--verify=5", "--h5", "--"]


def test_unknown_flags_after_the_script_pass_through(tmp_path):
    s = _script(tmp_path)
    args, rest = _parse([s, "--depth=4", "--lr", "0.1", "-v"])
    assert not args.h5
    assert rest == ["--depth=4", "--lr", "0.1", "-v"]


def test_unknown_flag_before_the_script_is_an_error(tmp_path, capsys):
    s = _script(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _parse(["--depth", "4", s])
    assert exc.value.code == 2
    assert "--depth" in capsys.readouterr().err


def test_abbreviated_install_flag_is_not_guessed(tmp_path, capsys):
    s = _script(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _parse(["--verif", "5", s])
    assert exc.value.code == 2


def test_script_with_its_own_flag_of_the_same_name_is_refused(tmp_path, capsys):
    s = _script(tmp_path, _H5_SCRIPT)
    with pytest.raises(SystemExit) as exc:
        _parse([s, "--h5"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--h5" in err
    # both readings and both spellings are named
    assert "before" in err and "--" in err and "train.py" in err


def test_script_flag_that_abbreviates_to_ours_is_refused(tmp_path, capsys):
    # argparse in the script would accept --verify as --verify-every
    s = _script(tmp_path, _H5_SCRIPT)
    with pytest.raises(SystemExit) as exc:
        _parse([s, "--verify=5"])
    assert exc.value.code == 2
    assert "--verify" in capsys.readouterr().err


def test_script_with_its_own_flag_both_spellings_work(tmp_path):
    s = _script(tmp_path, _H5_SCRIPT)
    args, rest = _parse(["--h5", s, "--", "--h5"])
    assert args.h5 and rest == ["--h5"]
    args, rest = _parse([s, "--", "--h5"])
    assert not args.h5 and rest == ["--h5"]


@pytest.mark.parametrize("flag", ["--help", "-h", "-m"])
def test_help_and_module_flag_after_the_target_are_refused(tmp_path, flag, capsys):
    s = _script(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _parse([s, flag])
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err


def test_module_target_flags_after(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "train.py").write_text(_PLAIN_SCRIPT)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))  # `python -m` puts cwd first
    args, rest = _parse(["-m", "pkg.train", "--depth=4", "--h5"])
    assert args.module == "pkg.train" and args.h5
    assert rest == ["--depth=4"]


def test_module_target_whose_source_cannot_be_read_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _parse(["-m", "no_such_pkg.train", "--h5"])
    assert exc.value.code == 2
    assert "--h5" in capsys.readouterr().err
    # no install flag after it: nothing to check, the target runs as before
    args, rest = _parse(["-m", "no_such_pkg.train", "--depth=4"])
    assert rest == ["--depth=4"]



def test_a_script_after_a_module_is_the_module_s_argument(tmp_path):
    # as with `python -m mod train.py`
    s = _script(tmp_path)
    args, rest = _parse(["-mpkg.mod", s])
    assert args.module == "pkg.mod" and args.script is None and rest == [s]


def test_help_before_the_target_prints_install_help(capsys):
    with pytest.raises(SystemExit) as exc:
        _parse(["--help"])
    assert exc.value.code == 0
    assert "--verify" in capsys.readouterr().out


def test_quiet_silences_the_taken_flag_note(tmp_path, capsys):
    s = _script(tmp_path)
    args, rest = _parse([s, "--quiet", "--h5"])
    assert args.quiet and args.h5 and rest == []
    assert capsys.readouterr().err == ""


# ── the install command's edge cases ──


def test_module_lookup_follows_python_package_first(tmp_path, monkeypatch, capsys):
    # Python runs the package dup/__main__.py, not dup.py; the collision
    # check must read the same file.
    (tmp_path / "dup.py").write_text("pass\n")
    (tmp_path / "dup").mkdir()
    (tmp_path / "dup" / "__init__.py").write_text("")
    (tmp_path / "dup" / "__main__.py").write_text(_H5_SCRIPT)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        _parse(["-m", "dup", "--h5"])
    assert exc.value.code == 2
    assert "--h5" in capsys.readouterr().err


def test_double_dash_before_the_target_passes_everything(tmp_path, monkeypatch):
    s = _script(tmp_path)
    args, rest = _parse(["--h5", "--", s, "--quiet", "--verify=5"])
    assert args.h5 and not args.quiet and args.verify == 0
    assert args.script == s and rest == ["--quiet", "--verify=5"]
    # a dash-led script name is reachable this way
    monkeypatch.chdir(tmp_path)
    (tmp_path / "-train.py").write_text(_PLAIN_SCRIPT)
    args, rest = _parse(["--", "-train.py", "x"])
    assert args.script == "-train.py" and rest == ["x"]


@pytest.mark.parametrize("spelling", [["-mpkg.train"], ["-m=pkg.train"]])
def test_compact_module_spellings(tmp_path, monkeypatch, spelling):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "train.py").write_text(_PLAIN_SCRIPT)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    args, rest = _parse([*spelling, "--depth=4", "--h5"])
    assert args.module == "pkg.train" and args.h5 and rest == ["--depth=4"]


def test_missing_value_after_the_script_does_not_eat_the_script(tmp_path, capsys):
    s = _script(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _parse([s, "--cache-dir"])
    assert exc.value.code == 2
    assert "--cache-dir" in capsys.readouterr().err
