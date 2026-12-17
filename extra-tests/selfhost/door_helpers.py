"""What the self-host preview tests need of the front door's own tests: an owner token and actor key, hooks that
record a removed workspace, a call to a door, a sign-up POST, a preview snapshot written as the door reads it, and
a git commit of a test tree."""
import hashlib
import http.client
import json
import os
import subprocess
from pathlib import Path

import door_preview
import frontdoor

OWNER = "o" * 32
KEY = b"actor-key"
PASSWORD = "correct horse battery"


class Hooks(frontdoor.Hooks):
    """A door's hooks that remove a person's workspace by recording whom."""
    def __init__(self):
        self.removed = []

    def remove_person_workspace(self, person):
        self.removed.append(person)
        return {"ok": True, "removed": person}


def call(port, method, path, headers=None, body=None, timeout=60):
    """One request to the door on ``port``: (response, body). 60 s, because a sign-up's password hash waits its turn
    behind the others' (door_logins HASH_WAIT_S)."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data


def post(port, path, body, **headers):
    """A door page's own POST (same origin, JSON): (status, the session cookie it set or None, the reply)."""
    page = {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json", **headers}
    r, data = call(port, "POST", path, page, json.dumps(body))
    session = next((c.split(";")[0] for c in r.headers.get_all("Set-Cookie") or ()
                    if c.startswith(frontdoor.COOKIE + "=")), None)
    return r.status, session, json.loads(data)


SHELL = b'<!doctype html><html lang="en" data-kg-preview="1"><title>KernelScope</title>' + b"<p>the page</p>" * 200
STATUS = b'{"preview": true, "allow_run": false}'
PANE = b'{"lines": ["FMA R0, R1, R2, R3"]}'
SCRIPT = b"// the page's script\n" * 100
ATLAS = b'{"rows": []}'
ENTRIES = [
    ("GET", "/lineinfo/", None, "text/html; charset=utf-8", SHELL,
     {"content-security-policy": "default-src 'self'"}),
    ("GET", "/lineinfo/app.js?v=abc123", None, "application/javascript", SCRIPT, {}),
    ("GET", "/lineinfo/api/status", None, "application/json", STATUS, {}),
    ("POST", "/lineinfo/api/sass_pane", {"name": "demo_saxpy_fma", "function": "saxpy"}, "application/json", PANE, {}),
    ("GET", "/isa/api/atlas_index?arch=sm_100a", None, "application/json", ATLAS, {}),
]


def write_snapshot(folder, entries=ENTRIES, inputs="r1", **manifest):
    """A preview snapshot in ``folder`` as `cudaexplorer preview-build` writes one: its blobs and its manifest."""
    (folder / door_preview.BLOBS).mkdir(parents=True, exist_ok=True)
    rows = []
    for method, path, body, ctype, data, headers in entries:
        sha = hashlib.sha256(data).hexdigest()
        (folder / door_preview.BLOBS / sha).write_bytes(data)
        row = {"method": method, "path": path, "status": 200, "type": ctype, "sha256": sha}
        rows.append({**row, **({"body": body} if method == "POST" else {}), **({"headers": headers} if headers else {})})
    doc = {"schema": door_preview.SCHEMA, "kernel": "demo_saxpy_fma", "inputs": inputs, "entries": rows, **manifest}
    (folder / door_preview.MANIFEST).write_text(json.dumps(doc))
    return folder


def git(root: Path, *args: str) -> None:
    """``git -C root ARGS`` as a test's own author, with no hook, signing or GIT_ variable of whoever runs it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                   check=True, capture_output=True, env=env)


def commit(root: Path) -> None:
    """Commit the whole tree ``root`` as it is, so it is the build's commit (preview_build.page_files)."""
    git(root, "add", "--all", ".")
    git(root, "commit", "-q", "--allow-empty", "-m", "the tree")
