run_cubin / run_cubin_batch / submit_cubin_batch `place` on an entry of
`inputs` or `outputs`, and profile_cubin `buffers[].place`: put that
buffer in one die's memory on a B200 or B300. The values are server_status
capabilities.run_cubin_place: `side0` and `side1` (one locality domain),
`any` (the side this process has placed fewer bytes on) and `stripe`
(16 MiB chunks alternating between the two sides; `both` is its alias).

Each placed buffer is its own allocation, made in the KernelBox process
with the CUDA 13.4 locality API (cuMemCreate on
CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN) and handed to the worker as
file descriptors, with no daemon and no MPS. The driver's own record of
each chunk's domain is read back when it is made, and a chunk it put
elsewhere refuses the item. A placed buffer is zeroed before its first
use and before it is freed, and it is rounded up to the domain's
allocation granularity (a stripe to whole 16 MiB chunks), so place large
buffers.

On several GPUs (gpu_count or multi_gpu) each placed buffer has one copy
per GPU, each on that GPU's own domain of the side asked, at the same
2^40-byte stride as every other buffer. Every GPU may read and write
every copy. GPU 0's bytes are copied to the others before the first
launch after a bind, an input refresh or an output reset, as the arenas
are; between launches each GPU keeps what it wrote. Each placed buffer
reserves (GPUs - 1) x 2^40 bytes of address space, so on 8 GPUs place
at most about a dozen buffers.

The echo: a result whose item placed buffers carries
"mlop": {placed: [{kind, index, name, bytes, place, side, backend}],
placed_backend: "locality"}, with `copies` on several GPUs. `side` is
the driver's read-back over every copy: 0 or 1, or 2 for a stripe. A client that asked for placement must refuse a
result without that echo, or one whose side differs from the request.

Refused by name: a GPU with one locality domain (`one_side`: an H100,
sm_120, MIG; refused before dispatch for architectures outside
sm_100a and sm_103a on this distribution), a driver below the CUDA 13.4 API
(`no_locality_api`), an unknown value, and a stripe of more chunks (over
every GPU's copy) than one bind carries. A
placement is never silently dropped. To run the kernel on one side's SMs
as well, see kbox_help('exec_side').
