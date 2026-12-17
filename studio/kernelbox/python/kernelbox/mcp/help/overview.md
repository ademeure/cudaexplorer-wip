KernelBox compiles, inspects and measures CUDA kernels. Start with
kbox_orient for your permissions and limits, then gpu_catalog to
check which cards this installation offers. Ask kbox_help for a tool
or topic, for example kbox_help({"topic":"run_cubin.outputs"}).

From a checkout with the default Everything deployment on Modal, try

    uv run cx.py --kbox status
    uv run cx.py --kbox tools
    uv run cx.py --kbox describe run_cubin
    uv run cx.py --kbox call kbox_help '{"topic":"plan"}'

For KernelBox MCP only, replace --kbox with --kernelbox-only. For a
local worker use --config "$CX_CONFIG" --kbox from the running local.py
session. These calls need no GPU. Modal can still charge for CPU use.

To run examples/scale.json after checking the deployment and budget,
use one command for the installation you chose. Each starts GPU work.

    uv run cx.py --kbox --boundary modal --gpu-type L4 call run_cubin @examples/scale.json
    uv run cx.py --kernelbox-only --boundary modal --gpu-type L4 call run_cubin @examples/scale.json
    uv run cx.py --config "$CX_CONFIG" --kbox --boundary local --gpu-type "$CX_GPU" call run_cubin @examples/scale.json

A CPU-only local worker can disassemble a kernel. It cannot run one.

Run and profile
  run_cubin / run_cubin_batch  → launch cubins or CUDA source under a
                                 plan; outputs, digests, timings,
                                 repeat, numscope, sanitizer, coredump;
                                 return_compiled shows the SASS
  submit_cubin_batch / batch_status / batch_result /
  batch_cancel                 → run_cubin_batch with live state
  run_harness                  → your own Python test file: check
                                 against PyTorch, then time it
                                 (Modal backend only;
                                 kbox_help('harness'))
  profile_cubin / profile_cubin_batch → Nsight Compute on a cubin
                                 (not on every
                                 deployment: check
                                 capabilities.profile_cubin;
                                 kbox_help('profile_cubin'))

Compile and inspect:
  disassemble_kernel           → PTX + SASS via NVRTC + nvdisasm
                                 (a local-GPU server: any tier,
                                 none on a network one with its
                                 include jail off; Modal: admin)
  precompile_kernels           → warm the cubin cache (admin, Modal)
  sass_lookup / sass_analyze / sass_reschedule / sass_resize
  compileiq_capabilities / compileiq_start / compileiq_status /
  compileiq_result / compileiq_cancel / compileiq_list
                               → ptxas heuristic search, where
                                 installed (kbox_help('compileiq'))

Data and state:
  stage_blob / stage_blob_status / fetch_blob → big inputs/outputs
  promote_blob → a returns/ blob copied to staging/ for the next run
  share_blob → a blob you staged, handed to another client (staged blobs are your own)
  artifact_list / artifact_read / artifact_delete
  server_status / gpu_queue / gpu_queue_cancel / gpu_warm / gpu_lease_prefetch

KernelScope in Everything has a separate MCP endpoint. Use its ktime
tool to find stalls, sass_trace to inspect register values and
inline_sass to edit CUDA. Run uv run cx.py --studio tools to see
the menu. The shared SASS guides use KernelScope's help and editing
tools. On KernelBox, read kbox_help topics sass, b200, sm100a and
sm120 and use the sass_edit tools for changes to a cubin.

Before the first GPU call
  * An omitted gpu_type runs on the server's default GPU
    (gpu_catalog's default_gpu_type), not the one you built for. A
    result's gpu.device_name and gpu.sm_arch name the GPU that ran.
  * NCU (profile_cubin) is not on every deployment
    (capabilities.profile_unavailable says why). Without it, time with
    run_cubin's benchmark and use KernelScope's ktime and sass_trace.
  * On Modal a cold GPU first waits for a machine: often seconds, but
    a cold B200 can take 3-5 minutes. The server waits up to
    server_status config.placement_s (default 300 s) for it on top of
    the run's budget; that wait is not charged to the run.

Tool descriptions are intentionally short — call kbox_help('<tool>')
for the full surface. Useful concept topics:
  plan / repeat / cooperative / sanitizer / coredump / salvage / l2_start /
  page_side / locality / machine / metric_instances / share_identical_cubins /
  place / exec_side / disasm / compileiq / errors / traps /
  agent_permissions / batching
