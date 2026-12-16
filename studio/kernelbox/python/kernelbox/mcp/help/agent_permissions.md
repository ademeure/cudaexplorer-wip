Connecting an MCP client

Run one command from the checkout on the computer where you will
start your client. Use the same account and environment as deploy.py.

    uv run cx.py --kbox config
    uv run cx.py --kernelbox-only config
    uv run cx.py --config "$CX_CONFIG" --kbox config

The first selects the KernelBox service in Everything. The second
uses a standalone KernelBox deployment. The last uses the installation
file printed by local.py for an optional local worker. Run local.py
again after stopping it and refresh the client configuration.

Merge the printed mcpServers entry into your client's settings. The
command reads credentials by path. Keep the installation file private
and out of version control. Restart the client and check server_status
and gpu_catalog before authorizing GPU work.

The adapter allows CPU requests by default. To enable GPU jobs on
Modal, add --boundary modal --gpu-type L4 before config, using the
card you selected at deployment. For a dedicated GPU server, add
--boundary local --gpu-type "$CX_GPU" instead. Replace the client
entry and restart the client. See docs/clients.md for examples.

Allow the tools your task needs. A client may prompt separately for
each tool. Review launches, GPU reservations, campaigns and changes to
stored artifacts before approving them. On Modal, the owner pays for
the compute. The server still enforces your token's permissions and
limits. kbox_orient reports those limits.
