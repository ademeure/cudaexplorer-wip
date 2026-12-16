"""Compile the scale example locally and print one request for cx.py. No GPU is used."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


TARGETS = ("sm_75", "sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a")


def request(arch, *, launch=False):
    if arch not in TARGETS:
        raise ValueError("Choose an architecture with assembler support.")
    plan = json.loads(Path(__file__).with_name("scale.json").read_bytes())
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "scale.cu").write_text(plan.pop("kernel_source"), encoding="utf-8")
        subprocess.run(["nvcc", f"-arch={arch}", "--cubin", "scale.cu", "-o", "scale.cubin"],
                       cwd=root, stdout=subprocess.DEVNULL, check=True)
        encoded = base64.b64encode((root / "scale.cubin").read_bytes()).decode("ascii")
    if launch:
        del plan["return_compiled"]  # Only available for source requests.
        return {**plan, "cubins": [encoded]}
    return {"cubin_b64": encoded, "kernel": plan["func_names"][0], "arch": arch}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=TARGETS, help="Target the GPU that will run this kernel.")
    parser.add_argument("--launch", action="store_true", help="Print a run_cubin request instead of sass_analyze.")
    args = parser.parse_args()
    try:
        print(json.dumps(request(args.arch, launch=args.launch)))
    except FileNotFoundError as exc:
        if exc.filename != "nvcc":
            raise
        parser.exit(1, "Add the CUDA Toolkit bin directory to PATH. See docs/local.md.\n")
    except subprocess.CalledProcessError as exc:
        parser.exit(1, f"nvcc failed with exit code {exc.returncode}. See the compiler output above.\n")
