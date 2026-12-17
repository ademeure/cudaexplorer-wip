#!/usr/bin/env python3
"""Select the CUDA 13.5 compatibility driver before the container starts Python. In a container
that Modal memory-snapshots, the choice waits for the restore instead (link_driver), because the
snapshot is restored on hosts whose driver this container never saw."""
import os
import subprocess
import sys

COMPAT_DIR = '/usr/local/cuda-13.5/compat'
# A snapshotting container starts Python with this directory at the front of its library search
# path. The dynamic loader keeps the search path a process started with, so a restored process
# cannot be given another one: link_driver writes the restore's choice into this directory
# instead, before anything loads libcuda.
DEFERRED_DIR = '/opt/kbox-cuda-driver'
# Until then the directory holds these names as empty files. Modal's snapshot phase can reach the
# host's libcuda (10-23: /usr/lib/x86_64-linux-gnu/libcuda.so.610.57.04), and `import torch` loads
# it through cuBLASLt's initialisation; glibc stops at a file too short instead of searching on,
# so every load of libcuda fails before the restore and nothing in the snapshot holds a driver.
PLACEHOLDERS = ('libcuda.so', 'libcuda.so.1')


def uses_compat(driver_versions):
    try:
        branches = {int(v.strip().split('.')[0]) for v in driver_versions if v.strip()}
    except ValueError:
        return False
    # NVIDIA supports CUDA 13.x VMM on these older production driver branches.
    # A 615 or newer host keeps its own driver (13.4's API or newer); the 13.5 package over a 615
    # kernel driver was never measured, and every 13.5-built cubin runs on 615 by minor-version
    # compatibility.
    return len(branches) == 1 and next(iter(branches)) in {580, 590, 595, 610}


def driver_environment(driver_versions, environ):
    env = dict(environ)
    if uses_compat(driver_versions):
        env['LD_LIBRARY_PATH'] = COMPAT_DIR + (':' + env['LD_LIBRARY_PATH']
                                               if env.get('LD_LIBRARY_PATH') else '')
    return env


def host_driver_versions():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return result.stdout.splitlines() if result.returncode == 0 else []


def snapshotting(environ):
    """Modal sets this in every container that takes or restores a memory snapshot."""
    return environ.get('MODAL_ENABLE_SNAP_RESTORE') == '1'


def deferred(environ, directory=None):
    return (directory or DEFERRED_DIR) in (environ.get('LD_LIBRARY_PATH') or '').split(':')


def _clear(directory):
    os.makedirs(directory, exist_ok=True)
    for name in os.listdir(directory):
        os.unlink(os.path.join(directory, name))


def deferred_environment(environ, directory=None):
    """The environment of a container about to be snapshotted: ``directory`` leads the library
    search path and holds the empty PLACEHOLDERS, so no libcuda loads until link_driver replaces
    them."""
    directory = directory or DEFERRED_DIR
    _clear(directory)
    for name in PLACEHOLDERS:
        open(os.path.join(directory, name), 'w').close()
    env = dict(environ)
    env['LD_LIBRARY_PATH'] = directory + (':' + env['LD_LIBRARY_PATH']
                                          if env.get('LD_LIBRARY_PATH') else '')
    return env


def link_driver(driver_versions, directory=None, compat_dir=None, host_dir=None):
    """After a restore and before anything loads libcuda: link every compatibility library into
    ``directory`` on a host that needs them, and on one that does not, the host's libraries of
    the same names from ``host_dir`` (where a fresh process found its libcuda), or nothing.
    Returns whether it linked the compatibility libraries."""
    directory, compat_dir = directory or DEFERRED_DIR, compat_dir or COMPAT_DIR
    _clear(directory)
    compat = uses_compat(driver_versions)
    source = compat_dir if compat else host_dir
    if source:
        for name in sorted(os.listdir(compat_dir)):
            if os.path.exists(os.path.join(source, name)):
                os.symlink(os.path.join(source, name), os.path.join(directory, name))
    return compat


def _say(line):
    # one line in the container log says which libcuda every process here loads; a closed or
    # broken stderr must not stop the command or reach its stdout
    try:
        os.write(2, line.encode())
    except OSError:
        pass


def main():
    if len(sys.argv) < 2:
        raise SystemExit('The CUDA compatibility entrypoint needs a command')
    if snapshotting(os.environ):
        try:
            env = deferred_environment(os.environ)
        except OSError as exc:
            # kernelbox refuses to snapshot a container whose driver was chosen before it
            _say(f'[kbox-cuda-compat] memory snapshot, but {DEFERRED_DIR} is unusable ({exc}): '
                 'choosing the driver now\n')
        else:
            _say('[kbox-cuda-compat] memory snapshot: the driver is chosen after the restore\n')
            os.execvpe(sys.argv[1], sys.argv[1:], env)
    versions = host_driver_versions()
    env = driver_environment(versions, os.environ)
    chosen = ('the CUDA 13.5 compatibility driver' if env.get('LD_LIBRARY_PATH') != os.environ.get('LD_LIBRARY_PATH')
              else "the host's driver")
    _say(f"[kbox-cuda-compat] host driver {','.join(sorted(set(v.strip() for v in versions))) or 'unknown'}: "
         f"using {chosen}\n")
    os.execvpe(sys.argv[1], sys.argv[1:], env)


if __name__ == '__main__':
    main()
