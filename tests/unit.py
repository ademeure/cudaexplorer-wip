# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pytest==9.1.1", "numpy==2.5.3", "zstandard==0.25.0", "pyelftools==0.33", "blake3==1.0.10",
#                 "mcp==1.30.0", "h5py==3.16.0", "modal==1.5.5", "libclang==18.1.1"]
# ///
"""The quick CPU suite: the code most edits can break, in about ten seconds. tests/extra.py runs the rest."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
IMPORTS = (
    "core", "studio/kerneltools/python", "studio/kernelbox/python",
    "studio/kernelscope/src", "studio/kernelscope/capture", "studio",
    "sass-isa/tools", "sass-isa/tools/stall", "sass-isa/timing",
)
# Files under extra-tests/. tests/extra.py runs every other file there.
QUICK = (
    # SASS text, control words and the assembler round trip, which skips without a local build
    "core/test_sass_text_split.py", "core/test_sass_text_writes.py", "core/test_sass_text_depbar.py",
    "core/test_sass_memory.py", "isa/test_ctrl_fields.py", "isa/test_control_word_no_truncation.py",
    "isa/test_roundtrip_predicate.py", "isa/test_roundtrip_operand_edit_alias.py",
    "isa/test_assembler_tables.py",
    # Cubins, launch inputs and the shipped tables
    "core/test_elf_sections.py", "kernelscope/test_cubin_wire.py", "core/test_run_cubin_schema.py",
    "core/test_launch_attrs_vocabulary.py", "core/test_names.py", "core/test_shipped_tables.py",
    "core/test_sched_presets.py", "kerneltools/test_vsass_names_formatters.py",
    # What agents and the browser see, and what an installation packs
    "core/test_mcp_tool_surface.py", "core/test_local_editor.py", "core/test_packaging.py",
    # Installing, signing in, releases and the starting examples
    "core/test_notices.py", "core/test_install_options.py", "security/test_door.py",
    "core/test_release_pins.py", "security/test_inputs.py", "security/test_local_serve.py",
    "security/test_rotate_tokens.py", "isa/test_scheduler_tables.py", "core/test_local_launcher.py",
    "core/test_cuda_only.py", "kernelscope/test_examples.py",
    "security/test_published_release.py",
)


def run(cases, flags):
    env = dict(os.environ, KBOX_MCP_OFFLINE="1", SASS_SCHED_DATA=str(ROOT / "scheduler"),
               PYTHONPATH=os.pathsep.join(str(ROOT / part) for part in IMPORTS),
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONNOUSERSITE="1")
    for name in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "MODAL_SERVER_URL", "KG_LIVE"):
        env.pop(name, None)
    return subprocess.call([sys.executable, "-m", "pytest", "-q", "--import-mode=importlib",
                            *cases, *flags], cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(run(["extra-tests/" + p for p in QUICK], sys.argv[1:]))
