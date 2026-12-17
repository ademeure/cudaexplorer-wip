#!/usr/bin/env python3
"""smoke_check — a read-only health check of a running CUDA Explorer studio.

It walks the whole serving surface end to end (the ISA Viewer, the KernelScope
serve, a kernel's patch stack, the execution boundary, the textedit dump path
and the offline vsass import), prints one ``PASS`` or ``FAIL`` line per check,
and exits non-zero if any check failed. A green run says the studio is fine to
use, and a red one names the part to look at, in seconds (up to about 20 s
when the dump is cold). A self-hosted studio can run it after an upgrade, or
every morning from cron.

Design constraints, and why:

* **stdlib only, no venv needed.**  The check must run when the studio's
  Python environment is the very thing that broke (the vsass check exists to
  catch that), and it must be schedulable from cron or systemd without an
  activation dance.  ``urllib`` + ``json`` only; no project imports at
  module scope.
* **No GPU money.**  Every check is read-only or dump-only: nothing mutates
  the patch stack and nothing dispatches a kernel, so it does not prove a GPU
  round trip.  The boundary check does reach the serve's default execution
  boundary (a KernelBox MCP server, such as Modal), but only for a *server
  status* call, with no GPU dispatch and no GPU seconds.
* **Every request has a timeout.**  A check that hangs is worse than one that
  fails, because cron would stack instances and nobody would learn anything.
  10 s for plain calls, 30 s for the boundary (a Modal boundary may
  cold-start a container), 60 s for the textedit dump (a cold dump can take
  about 18 s).
* **Fail closed, never "probably fine".**  A check passes only on the exact
  positive evidence it is looking for; a malformed body, a non-200, an
  unreachable host and a missing key are all FAIL, and the detail column
  says which.

Usage (the four targets are required; there is no machine default):

    python3 scripts/smoke_check.py --url http://127.0.0.1:8764 \
        --viewer-url http://127.0.0.1:8765 --kernel NAME --function SYMBOL
    python3 scripts/smoke_check.py --json ...  # machine-readable

``--function`` is the MANGLED symbol as the cubin names it (for example
``_Z9my_kernelPKfPfi``), not the C++ name ``my_kernel``: the dump looks the
function up in the cubin's symbol table.

Each target can come from the environment instead: ``KSCOPE_URL``,
``KSCOPE_VIEWER_URL``, ``KSCOPE_SMOKE_KERNEL``, ``KSCOPE_SMOKE_FUNCTION``.
A missing target is refused (exit 2) before any request is made.

See docs/SMOKE_CHECK.md for what each check proves and what its failure means.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# Set by main(); no default on purpose: a default host or kernel is someone else's box.
_VIEWER_URL = _SERVE_URL = _KERNEL = _FUNCTION = ""

_TARGETS = (("--url", "KSCOPE_URL", "the KernelScope serve URL"),
            ("--viewer-url", "KSCOPE_VIEWER_URL", "the ISA viewer URL"),
            ("--kernel", "KSCOPE_SMOKE_KERNEL",
             "a kernel artifact the serve holds"),
            ("--function", "KSCOPE_SMOKE_FUNCTION",
             "the mangled symbol of a function in that artifact, e.g. "
             "_Z9my_kernelPKfPfi, not my_kernel (for the textedit dump)"))
EXIT_USAGE = 2

_TIMEOUT = 10.0             # every plain API call
_BOUNDARY_TIMEOUT = 30.0    # /api/boundary may cold-start a Modal container
_DUMP_TIMEOUT = 60.0        # a cold textedit dump can take about 18 s

# check 7 imports lineinfo_split from this tree, not an installed copy
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SRC = os.path.join(_ROOT, "src")
_KERNELBOX = os.path.normpath(
    os.path.join(_ROOT, os.pardir, "kernelbox", "python"))
_KERNELTOOLS = os.path.normpath(
    os.path.join(_ROOT, os.pardir, "kerneltools", "python"))


class Fail(Exception):
    """A check's negative verdict; the message is the detail column, naming the evidence."""


# transport: one place, so every call carries a timeout
def _request(url: str, timeout: float, body: "dict | None" = None) -> dict:
    """GET (POST with ``body``) -> parsed JSON. A non-200 is always a Fail whatever the body
    claims, but the body is still parsed: refusals are structured 4xx JSON (a stale-base dump
    is a 409 with ``error``/``stage``) and that text is the diagnosis."""
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            code = r.status
    except urllib.error.HTTPError as e:
        raw, code = e.read().decode(), e.code
    except (urllib.error.URLError, OSError) as e:
        raise Fail(f"unreachable: {e}") from None
    try:
        d = json.loads(raw or "{}")
    except ValueError:
        raise Fail(f"HTTP {code}, body is not JSON "
                   f"({raw[:80]!r})") from None
    if not isinstance(d, dict):
        raise Fail(f"HTTP {code}, JSON is {type(d).__name__}, not an object")
    if code != 200:
        raise Fail(f"HTTP {code} [{d.get('stage', '?')}]: "
                   f"{d.get('error', raw[:100])}"
                   + (" (body claims ok:true)" if d.get("ok") else ""))
    return d


def _need_ok(d: dict, what: str) -> dict:
    if not d.get("ok"):
        raise Fail(f"{what}: ok={d.get('ok')!r} "
                   f"[{d.get('stage', '?')}] {d.get('error', '')}".rstrip())
    return d


# checks: each returns the detail string or raises Fail
def check_viewer() -> str:
    """1. ISA viewer: answers with arches loaded (an empty list means no schemas found)."""
    d = _request(_VIEWER_URL + "/api/archs", _TIMEOUT)
    archs = d.get("archs")
    if not isinstance(archs, list) or not archs:
        raise Fail(f"archs is {archs!r} (expected a non-empty list)")
    names = [a.get("arch") for a in archs if isinstance(a, dict)]
    return (f"{len(archs)} arches, current={d.get('current')}, "
            f"first={names[0] if names else '?'}")


def check_status() -> str:
    """2. Serve status and toolchain: nvcc still visible (a moved CUDA install breaks it first)."""
    d = _need_ok(_request(_SERVE_URL + "/api/status", _TIMEOUT), "status")
    tc = d.get("toolchain") or {}
    if not tc.get("available"):
        raise Fail(f"toolchain.available={tc.get('available')!r} "
                   f"(cuda_bin {tc.get('cuda_bin')!r})")
    return (f"nvcc {tc.get('nvcc_release')} at {tc.get('cuda_bin')}, "
            f"parse_mode {d.get('parse_mode')}")


def check_patches() -> str:
    """3. Patch stack: the artifact is registered; a non-zero active patch means the cubin run
    is not the pristine base."""
    q = urllib.parse.urlencode({"name": _KERNEL})
    d = _need_ok(_request(f"{_SERVE_URL}/api/patches?{q}", _TIMEOUT),
                 "patches")
    stack = d.get("stack") or []
    return (f"{_KERNEL} arch={d.get('arch')} active_patch="
            f"{d.get('active_patch')} stack={list(stack)} "
            f"known={len(d.get('patches') or {})}")


def _expected_gpu_backend(entry: dict) -> str:
    """``modal`` for a ``https://*.modal.run`` boundary, else ``local`` (a dedicated box fails
    closed when down, never moves to Modal)."""
    host = urllib.parse.urlsplit(str(entry.get("url") or "")).hostname or ""
    return "modal" if host.endswith(".modal.run") else "local"


def check_boundary() -> str:
    """5. Execution boundary: the default boundary answers (a status call, no kernel) with the
    backend it stands for; a silent fallback backend would make results untrustworthy."""
    d = _need_ok(_request(_SERVE_URL + "/api/boundary", _BOUNDARY_TIMEOUT),
                 "boundary")
    name, default = d.get("boundary"), d.get("default_boundary")
    if not name or name != default:
        raise Fail(f"probed boundary {name!r}, but the serve's default is "
                   f"{default!r}")
    entry = next((b for b in d.get("boundaries") or []
                  if isinstance(b, dict) and b.get("name") == name), None)
    if entry is None:
        raise Fail(f"default boundary {name!r} is not in the serve's "
                   "boundary registry")
    ss = d.get("server_status") or {}
    backends = ss.get("backends") or d.get("backends") or {}
    gpu, want = backends.get("gpu"), _expected_gpu_backend(entry)
    if gpu != want:
        raise Fail(f"boundary {name!r} ({entry.get('url')}) reports "
                   f"backends.gpu={gpu!r} (expected {want!r})")
    q = ss.get("gpu_queue") or {}
    return (f"{name} ({d.get('gpu_type')}) gpu={gpu}, queue waiting="
            f"{q.get('waiting')} active={q.get('active_count')}, uptime "
            f"{ss.get('uptime_s')}s")


def check_dump() -> str:
    """6. Textedit dump (dump_only, non-mutating): cubin location, disassembly and the SASS
    renderer in one call, proving editing could start now."""
    d = _need_ok(_request(_SERVE_URL + "/api/sass_textedit", _DUMP_TIMEOUT,
                          {"name": _KERNEL, "function": _FUNCTION,
                           "dump_only": True, "base": True}), "sass_textedit")
    n = d.get("n_instructions")
    if not isinstance(n, int) or n <= 0:
        raise Fail(f"n_instructions={n!r} (expected > 0)")
    if not d.get("text"):
        raise Fail("dump carried no text")
    # base_sha256 gates every apply: a missing or malformed one is caught here
    sha = d.get("base_sha256")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise Fail(f"base_sha256={sha!r} "
                   f"(expected 64 lowercase hex chars)")
    return (f"{_FUNCTION}: {n} instructions, regcount {d.get('regcount')}, "
            f"base_sha256 {sha[:12]}, active_patch "
            f"{d.get('active_patch') or 0}")


def check_vsass_offline() -> str:
    """7. Offline vsass expand -> allocate over a synthetic one-V0 kernel, no server: catches a
    broken interpreter, venv or syntax error even when the serve is down."""
    for p in (_SRC, _KERNELTOOLS, _KERNELBOX):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from lineinfo_split import vsass, vsass_expand   # noqa: PLC0415 (by design)
    except Exception as e:                        # ImportError + syntax
        raise Fail(f"import lineinfo_split.vsass from {_SRC}: "
                   f"{type(e).__name__}: {e}") from None
    text = ("\n".join([
        ".set i = 4",
        "[0x0] MOV R{i}, RZ ;",
        "[0x10] IADD3 R5, R{i}, 0x1, RZ ;",
        "[NEW] MOV V0, RZ ;",
        "[0x20] EXIT ;",
    ]))
    try:
        lines, env = vsass_expand.expand(text)
        alloc = vsass.allocate(lines, on_pressure="strict")
    except Exception as e:
        raise Fail(f"{type(e).__name__}: {e}") from None
    if env.get("i") != 4:
        raise Fail(f"expand env i={env.get('i')!r} (expected 4)")
    if "R4" not in lines[0]:
        raise Fail(f"expand did not interpolate R{{i}}: {lines[0]!r}")
    phys = (alloc.mapping or {}).get("V0")
    if not phys or not re.fullmatch(r"R\d+", phys):
        raise Fail(f"no physical register for V0 (mapping={alloc.mapping!r})")
    if any("V0" in ln for ln in alloc.lines):
        raise Fail("V0 survived allocation in the emitted lines")
    return (f"{len(lines)} expanded lines, V0 -> {phys}, mode "
            f"{alloc.mode} (src {_SRC})")


# driver
_CHECKS = [
    ("viewer_archs", "ISA viewer /api/archs", check_viewer),
    ("serve_status", "kscope /api/status", check_status),
    ("patches", "patch stack", check_patches),
    ("boundary", "execution boundary", check_boundary),
    ("textedit_dump", "textedit dump_only", check_dump),
    ("vsass_offline", "vsass import + dry loop", check_vsass_offline),
]


def main(argv=None) -> int:
    global _SERVE_URL, _VIEWER_URL, _KERNEL, _FUNCTION
    p = argparse.ArgumentParser(
        prog="smoke_check", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", action="store_true", dest="as_json",
                   help="emit a machine-readable result list on stdout")
    for flag, env, what in _TARGETS:
        p.add_argument(flag, default=os.environ.get(env, ""),
                       help=f"{what} (or ${env}; required)")
    a = p.parse_args(argv)

    missing = [(flag, env, what) for flag, env, what in _TARGETS
               if not getattr(a, flag[2:].replace("-", "_")).strip()]
    if missing:
        print("smoke_check: refusing to run without explicit targets; "
              "there is no default host or kernel.", file=sys.stderr)
        for flag, env, what in missing:
            print(f"  missing {what}: pass {flag} or set {env}",
                  file=sys.stderr)
        return EXIT_USAGE

    _SERVE_URL, _VIEWER_URL = a.url.rstrip("/"), a.viewer_url.rstrip("/")
    _KERNEL, _FUNCTION = a.kernel.strip(), a.function.strip()

    results = []
    for key, label, fn in _CHECKS:
        t0 = time.time()
        try:
            ok, detail = True, fn()
        except Fail as e:
            ok, detail = False, str(e)
        except Exception as e:                    # a check must never crash
            ok, detail = False, f"unexpected {type(e).__name__}: {e}"
        results.append({"check": key, "label": label, "ok": ok,
                        "skipped": False, "detail": detail,
                        "ms": int((time.time() - t0) * 1000)})

    # skipped checks count in neither numerator nor denominator
    ran = [r for r in results if not r["skipped"]]
    failed = [r for r in ran if not r["ok"]]
    skipped = len(results) - len(ran)
    if a.as_json:
        print(json.dumps({"ok": not failed, "failed": len(failed),
                          "ran": len(ran), "skipped": skipped,
                          "serve_url": _SERVE_URL,
                          "viewer_url": _VIEWER_URL,
                          "kernel": _KERNEL, "function": _FUNCTION,
                          "results": results}, indent=1))
    else:
        width = max(len(r["label"]) for r in results)
        for r in results:
            verdict = ("SKIP" if r["skipped"] else "PASS" if r["ok"]
                       else "FAIL")
            print(f"{verdict}  {r['label']:<{width}}  {r['detail']} "
                  f"[{r['ms']} ms]")
        print(f"\n{len(ran) - len(failed)}/{len(ran)} ok"
              + (f", {skipped} skipped" if skipped else "")
              + (f" — FAILED: {', '.join(r['check'] for r in failed)}"
                 if failed else " — the studio is healthy"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
