"""Personal KernelBox installer. Runs inside the user's dedicated Modal environment."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import sys
import time

import modal

import bootstrap
import deploy as cloud


def existing():
    """Recover an interrupted install as well as a working one. No studio owns this Secret."""
    name = bootstrap.KBOX_SECRET
    values = bootstrap.read_secrets([name])[name]
    suffix = bootstrap.secret_label_suffix(values, bootstrap.KBOX_LABEL_SUFFIX_COPY, name)
    try:
        config = json.loads(values.get(bootstrap.OPTS) or "{}")
        if values.get(bootstrap.MARK) or config["kernelbox_only"] is not True or not suffix:
            raise ValueError
        options = config["options"]
        agent = json.loads(values["KBOX_MCP_TOKENS_JSON"])["agents"]["agent"]
        if not isinstance(options, dict) or not agent["token"] or agent["tier"] != "standard":
            raise ValueError
    except (ValueError, KeyError, TypeError):
        bootstrap.die("This environment has a different KernelBox installation. Choose a new --env.")
    return suffix, {"agents": {"agent": agent}}, options


def configure(args, environment):
    with ThreadPoolExecutor(3) as pool:
        running = pool.submit(bootstrap.apps_here, environment)
        studio = pool.submit(bootstrap.secret_exists, args.app)
        found = bootstrap.secret_exists(bootstrap.KBOX_SECRET)
        apps = running.result()
        if studio.result() or args.app in apps:
            bootstrap.die("This environment belongs to a studio. Choose a new --env for --kernelbox-only.")
    if found:
        suffix, credentials, previous = existing()
    else:
        if args.command == "tokens" or {bootstrap.KBOX_APP, bootstrap.KBOX_GPU_APP}.intersection(apps):
            bootstrap.die("No standalone KernelBox credentials in this environment. Check --env.")
        suffix = secrets.token_hex(cloud.deploy_guard.LABEL_SUFFIX_HEX // 2)
        agent = bootstrap.mint_kbox_tokens()["agents"]["agent"]
        credentials = {"agents": {"agent": agent}}
        previous = None

    if args.command == "install":
        if not found and args.gpu_snapshots is None:
            args.gpu_snapshots = True
        options = bootstrap.options(args, previous, bootstrap.info()["arches"])
        if not options["gpu"]:
            options["gpu"] = bootstrap.check_gpu("L4", "full")
        if args.rotate_tokens:
            # after the checks above, so a run that cannot deploy changes nothing
            if not found:
                bootstrap.die("--rotate-tokens replaces the tokens of an installation, and this environment has "
                              "none yet. Check --env. Nothing was changed")
            _, credentials = bootstrap.rotate_tokens(
                args.rotate_tokens, None, None, {"KBOX_MCP_TOKENS_JSON": json.dumps(credentials)},
                lambda name, keys: modal.Secret.from_name(name).update(keys))
            bootstrap.say(f"tokens: replaced {args.rotate_tokens}; the deploy below restarts KernelBox with them")
        # Keep options with the existing Secret so updates need no installer Volume.
        # A standalone installation never sets the ownership mark of a full studio.
        settings = json.dumps({"kernelbox_only": True, "options": options})
        if not found:
            modal.Secret.objects.create(bootstrap.KBOX_SECRET, {
                "KBOX_MCP_TOKENS_JSON": json.dumps(credentials),
                bootstrap.KBOX_LABEL_SUFFIX_COPY: suffix, bootstrap.OPTS: settings,
            })
        env = bootstrap.worker_environment(options, suffix, bootstrap.release())
        env["KBOX_TRUSTED_POSTURE_AGENTS"] = "agent"
        env.pop("KBOX_MCP_GPU_PER_AGENT_CAP")     # no IDE here, so KernelBox's own cap fits
        phases = bootstrap.Phases()
        start = time.time()
        bootstrap.run([sys.executable, "-m", "kernelbox.deploy", "deploy", "--env", environment],
                      bootstrap.R / "studio/kernelbox/python", env)
        phases.mark("deploy KernelBox", start)
        phases.save_app_times()
        if found and previous != options:
            modal.Secret.from_name(bootstrap.KBOX_SECRET).update({bootstrap.OPTS: settings})

    url = bootstrap.kbox_endpoint()
    bootstrap.hand_back_data({"app": args.app, "kernelbox_only": True, "cpu_only": False,
                              "urls": f"mcp  {url}", "kbox_url": url, "kbox": credentials})


def main():
    args = bootstrap.parser().parse_args()
    if (args.command not in ("install", "tokens") or args.app != "cudaexplorer"
            or args.cpu_only or args.sweep_schedule or args.wake or args.stop_before_deploy
            or args.command == "install" and args.package != "full"):
        bootstrap.die("Run uv run deploy.py --kernelbox-only from your checkout.")
    environment = bootstrap.environment()
    run = secrets.token_hex(16)
    if bootstrap.take_lease(run, request_id=args.installer_request) is not None:
        bootstrap.die("Another installer is running in this environment. Wait for it to finish. "
                      f"If it stopped, its lock can last up to {bootstrap.LEASE_S // 60} minutes. "
                      "Then repeat the same --kernelbox-only command in the same environment.")
    try:
        configure(args, environment)
    finally:
        bootstrap.drop_lease(run)


if __name__ == "__main__":
    main()
