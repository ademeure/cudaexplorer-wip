#!/usr/bin/env python3
"""Write src/lineinfo_split/macro_gap.json: every predefined macro whose meaning differs
between nvcc's device pass and NVRTC, and every device function CUDA's headers define.

nvcc's device pass force-includes cuda_runtime.h, which brings in glibc's and libstdc++'s headers,
so it predefines about 2,600 macros where NVRTC predefines a few hundred of its own. KernelScope's
NVRTC path (lineinfo_split/nvrtc_path.py) leaves a source to nvcc under the choice auto when its
code names one of the listed names, because the two compilers would read that name differently.
A name is listed when

- nvcc defines it and NVRTC does not (``M_PI``, ``INT_MAX``, ``__GNUC__``),
- both define it but spell its value differently (``NULL`` is ``__null`` under nvcc and ``0``
  under NVRTC, ``16`` against ``16ul``), or
- NVRTC defines it and nvcc does not (``NV_IS_DEVICE``, ``va_start``, ``__CUDA_FTZ``), found by
  asking NVRTC about every identifier in its own libraries.

Function-like macros both define are not compared.

``header_functions`` lists each function with a body in a CUDA header that nvcc's device pass
reads (``__shfl_down_sync``, ``atomicAdd``, ``__ldg``), and each with a body in a system header
that the CUDA headers also name (``sqrt``, ``abs`` and the other ``<cmath>`` overloads). nvcc's line table names that function's
inlined code at its header line, called from the user's line, which is how ktime names an
inlined producer; NVRTC's builtin headers carry no line table, so it names the user's line
alone. A source that calls one builds with nvcc under auto.

Needs the CUDA toolkit, no GPU; about a minute. Run it with a Python that imports kerneltools and
rsi_core (core and studio/kerneltools/python on PYTHONPATH) and the cuda-bindings NVRTC the studio
pins, such as studio/kernelbox's .venv after its make sync-python, with the nvcc of the same toolkit,
after a toolkit change:

    PYTHONPATH=core:studio/kerneltools/python python3 studio/kernelscope/scripts/gen_macro_gap.py \\
        --nvcc /usr/local/cuda/bin/nvcc [--arch sm_100a]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "src", "lineinfo_split", "macro_gap.json")
SCHEMA = "kernelscope/macro-gap@2"
STRINGIFY = "#define KS_S_(x) #x\n#define KS_S(x) KS_S_(x)\n"


def device_pass(nvcc: str, arch: str, tmp: str, src: str, extra=()) -> str:
    """stdout of nvcc's device-pass preprocessor (from ``nvcc --dryrun``) run on ``src``."""
    stub = os.path.join(tmp, "stub.cu")
    with open(stub, "w") as fh:
        fh.write("__global__ void k() {}\n")
    dry = subprocess.run([nvcc, f"-arch={arch}", "-cubin", "--dryrun", stub, "-o",
                          os.path.join(tmp, "stub.cubin")], capture_output=True, text=True, check=True)
    lines = [ln[3:] for ln in dry.stderr.splitlines()
             if ln.startswith("#$ ") and "-D__CUDA_ARCH__=" in ln and " -E " in ln]
    if not lines:
        raise SystemExit("nvcc --dryrun named no device-pass preprocessor command")
    argv = shlex.split(lines[0])
    if "-o" in argv:
        i = argv.index("-o")
        del argv[i:i + 2]
    argv = [src if a.endswith("stub.cu") else a for a in argv]
    return subprocess.run(argv + list(extra), capture_output=True, text=True, check=True,
                          cwd=tmp).stdout


# words before "(" that never name a defined function
_NOT_FUNCTIONS = frozenset({
    "if", "while", "for", "switch", "catch", "sizeof", "return", "__attribute__", "decltype",
    "alignas", "alignof", "noexcept", "static_assert", "__declspec", "throw", "defined", "typeof",
    "__typeof__", "_Pragma", "__asm__", "asm", "__asm", "operator"})
# what may sit between a parameter list and the body
_QUALIFIER = re.compile(r"\s*(?:const\b|volatile\b|noexcept\s*(?:\([^)]*\))?|throw\s*\(\s*\)"
                        r"|__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)|&&?|override\b|final\b)")


def _definitions(text: str) -> set:
    """Names of the functions ``text`` defines with a body. A name after ``,``, ``:`` or ``(`` is a
    member initializer or a call, not a definition."""
    names = set()
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", text):
        before = text[max(0, m.start() - 40):m.start()].rstrip()
        if (m.group(1) in _NOT_FUNCTIONS or before[-1:] in (",", ":", "(", "=", "?", "[")
                or re.search(r"\boperator$", before)):      # a conversion operator names a type
            continue
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += (text[i] == "(") - (text[i] == ")")
            i += 1
        while True:
            q = _QUALIFIER.match(text, i)
            if not q or q.end() == i:
                break
            i = q.end()
        rest = text[i:i + 400].lstrip()
        if rest[:1] == "{" or (rest[:2] == "->" and -1 < rest.find("{") < (rest.find(";") % 401)):
            names.add(m.group(1))
    return names


def header_functions(preprocessed: str, cuda_root: str) -> list:
    """The functions whose inlined code nvcc's line table names at a header line: every function
    with a body in the CUDA headers of ``preprocessed`` (nvcc's device-pass output, whose
    ``# N "file"`` lines say which header each line came from), and every function with a body in
    a system header that the CUDA headers also name (libstdc++'s ``std::sqrt(float)`` in
    ``<cmath>``, which a device call to ``sqrt`` on a float reaches)."""
    cuda, system, current = [], [], None
    for line in preprocessed.splitlines():
        m = re.match(r'#\s*\d+\s+"([^"]+)"', line)
        if m:
            current = os.path.realpath(m.group(1)) if m.group(1)[:1] == "/" else None
        elif current and not line.lstrip().startswith("#"):
            (cuda if current.startswith(cuda_root + os.sep) else system).append(line)
    cuda_text = "\n".join(cuda)
    named_in_cuda = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", cuda_text))
    return sorted(_definitions(cuda_text) | (_definitions("\n".join(system)) & named_in_cuda))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", default="sm_100a")
    ap.add_argument("--nvcc", default=shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    args = ap.parse_args()
    from kerneltools.nvrtc_compile import compile_here
    # as a build compiles (no -rdc: it defines the device runtime's macros too)
    opts = [f"--gpu-architecture={args.arch}"]

    def defined_in_nvrtc(names):
        """The names NVRTC defines, by one compile per few thousand (each marks a kernel)."""
        out = set()
        for i in range(0, len(names), 4000):
            part = names[i:i + 4000]
            src = "".join(f'#ifdef {n}\nextern "C" __global__ void KS_DEF_{j}() {{}}\n#endif\n'
                          for j, n in enumerate(part))
            reply = compile_here(src.encode(), "probe.cu", opts)
            if reply["rc"]:
                raise SystemExit(f"the NVRTC probe failed: {reply['log'][:300]}")
            out |= {part[int(j)] for j in re.findall(r"\.entry KS_DEF_(\d+)", reply["ptx"] or "")}
        return out

    tmp = tempfile.mkdtemp(prefix="nvcc-macros-")
    try:
        empty = os.path.join(tmp, "empty.cu")
        open(empty, "w").close()
        nvcc = {}
        for line in device_pass(args.nvcc, args.arch, tmp, empty, ["-dM"]).splitlines():
            m = re.match(r"#define (\w+)(\(.*?\))? ?(.*)", line)
            if m:
                nvcc[m.group(1)] = m.group(2) is not None
        both = defined_in_nvrtc(sorted(nvcc))
        nvcc_only = sorted(set(nvcc) - both)
        # the value of each object-like macro both define, spelled by nvcc's preprocessor
        objs = sorted(n for n in both if not nvcc[n])
        probe = os.path.join(tmp, "values.cu")
        with open(probe, "w") as fh:
            fh.write(STRINGIFY + "".join(f'KS_VALUE "{n}" KS_S({n})\n' for n in objs))
        spelled = dict(re.findall(r'KS_VALUE "(\w+)" (".*")',
                                  device_pass(args.nvcc, args.arch, tmp, probe)))
        eq = ("__host__ __device__ constexpr bool ks_eq(const char* a, const char* b) "
              "{ return *a == *b && (*a == 0 || ks_eq(a + 1, b + 1)); }\n")
        # one failed static_assert per value NVRTC spells differently, 50 to a compile so the
        # log never reaches the front end's error limit
        differ = sorted(n for n in objs if n not in spelled)      # nvcc's own spelling failed
        checked = [n for n in objs if n in spelled]
        for i in range(0, len(checked), 50):
            part = checked[i:i + 50]
            src = STRINGIFY + eq + "".join(
                f'static_assert(ks_eq(KS_S({n}), {spelled[n]}), "KS_DIFF {n}");\n' for n in part)
            log = compile_here(src.encode(), "values.cu", opts)["log"]
            differ += [n for n in part if f"KS_DIFF {n}\"" in log]
        differ.sort()
        # NVRTC's own: every identifier in its libraries that it defines and nvcc does not
        lib_dir = os.path.join(os.path.dirname(os.path.realpath(args.nvcc)), "..", "lib64")
        words = set()
        for lib in glob.glob(os.path.join(lib_dir, "libnvrtc*.so*")):
            if os.path.islink(lib):
                continue
            with open(lib, "rb") as fh:
                words |= {w.decode() for w in re.findall(rb"[A-Za-z_][A-Za-z0-9_]{2,63}", fh.read())}
        # names a #ifdef may not test (the preprocessor's own)
        own = {"defined", "__VA_ARGS__", "__VA_OPT__", "__has_include", "__has_include_next",
               "__has_embed", "__has_cpp_attribute", "__has_attribute", "__has_builtin"}
        nvrtc_only = sorted(defined_in_nvrtc(sorted(words - set(nvcc) - own)))
        functions = header_functions(device_pass(args.nvcc, args.arch, tmp, empty),
                                     os.path.realpath(os.path.join(lib_dir, "..")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    version = subprocess.run([args.nvcc, "--version"], capture_output=True, text=True).stdout
    release = re.search(r"release ([0-9.]+)", version)
    names = sorted(set(nvcc_only) | set(differ) | set(nvrtc_only))
    with open(OUT, "w") as fh:
        json.dump({"schema": SCHEMA, "made_by": "studio/kernelscope/scripts/gen_macro_gap.py",
                   "toolkit": release.group(1) if release else None, "arch": args.arch,
                   "nvcc_macros": len(nvcc), "nvcc_only": len(nvcc_only),
                   "spelled_differently": differ, "nvrtc_only": len(nvrtc_only),
                   "names": names, "header_functions": functions}, fh, indent=1)
        fh.write("\n")
    print(f"{len(names)} names: {len(nvcc_only)} only nvcc defines, {len(differ)} both spell "
          f"differently, {len(nvrtc_only)} only NVRTC defines; {len(functions)} header functions "
          f"-> {os.path.relpath(OUT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
