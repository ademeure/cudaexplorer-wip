Locality domains are the two die sides of a B200 or B300. Each side has
its own SMs, DRAM and L2, and an SM reads its own side's memory faster:
on a B200 server a cold load takes about 550 cycles from the near side and 850
from the far one.

Read server_status().locality first. On a local GPU it says, per GPU,
how many domains the driver reports (domains), how many SMs each domain
is guaranteed (sms_per_domain: 70 on a 148-SM B200; the 8 left
over are supplemental SMs), the granularity a buffer on one domain rounds
up to, and locality_sreg: whether the locality registers read true
values there. domain_sms gives each domain's SM count as exec_side splits
it: guaranteed, and with_supplemental for exec_supplemental (76 and 72 on
a B200 server, so its supplemental SMs are 6 and 2). any_sms is the count of
exec_side "any", every domain's guaranteed SMs (140). Both counts with
the supplemental SMs or "any" need the R620 driver API (13050), and a
count that could not be split is null with a _why beside it.
locality_sreg is true only on a driver API (driver_api) of
13050, CUDA 13.5, or later, with two domains, on sm_100 or later. The
user-mode driver fills the table the registers read, so a
cuda-compat-13-5 library counts even over an older kernel driver. On
Modal the block says state "remote", because Modal's driver is not read
from this server. A GPU's row also has pageable_memory_access, which is
not about locality: 0 where a kernel reaches device memory alone, and 1
where the driver's HMM lets a process's kernels reach its host memory.
On such a GPU a worker turns that off for its own process and runs a
kernel only once the driver says it holds, so without the operator's
setting below, a 1 here refuses nothing by itself where the worker can
turn HMM off. Where the worker cannot (an nvidia_uvm version it knows no
flag for or cannot read, a machine that is not x86-64, a driver that
refuses its flag, a worker binary that does not export its ioctl()),
the run is refused with error code pageable_host_memory and words that
say why; under a required confinement without Landlock version 8, a
run with an NCU profile or a compute-sanitizer is refused with
confinement_unavailable first. On a personal install a person's run
meets the server's own check before any worker starts, which refuses
it with pageable_host_memory wherever the server can tell; elsewhere
the worker refuses it as it does the operator's. Whether or not HMM is
on, a driver that does not answer gives pageable_access_unknown. The
operator's KBOX_WORKER_PAGEABLE_ACCESS=allow makes the worker skip both
refusals for every run, so while it is set the server refuses a
person's kernel before any worker starts wherever its own read finds a
GPU that reads 1 or a driver that does not answer, even where the
worker could turn HMM off, whatever the Landlock version.

The registers. Where locality_sreg is true, a kernel reads its CTA's side
and whether its SM is a supplemental one in one instruction each:

  unsigned d, s;
  asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(d));
  asm volatile("mov.u32 %0, %%locality_domain_supplemental_sm;" : "=r"(s));

%locality_domain_id is the domain of the SM the CTA's cluster was
launched on, so it is the same for every CTA of a cluster.
%locality_domain_supplemental_sm is 1 when this CTA's SM is supplemental,
and it is per CTA. Both are PTX ISA 9.5 for sm_100 and later, so they
need ptxas 13.5 (the CUDA 13.5 toolkit); a 13.4 build fails loudly with
"requires PTX ISA 9.5". In SASS each read is S2R Rx, SR_VIRTID and an
LDC.U8 from a table the driver fills at c[0x0][0x40..0xbf], so a SASS
edit must never write or move that constant range.

Trap 1: size a persistent grid from the plan's num_sms, never from
%nsmid or the device's SM-count attribute. Inside a green context that
confines a run to one side's SMs, both still say the whole chip (148 on a
B200), so a grid sized from them launches more CTAs than can be resident
and a grid-wide spin barrier never completes. NVIDIA's cuSOLVER hung
exactly this way (CUDA 13.5 release notes).

Trap 2: below driver API 13.5 (13050), for example under a
cuda-compat-13-4 library, the registers read 0 for every CTA, silently,
and KernelBox does not refuse a run that reads them. On Modal the image's
cuda-compat library decides it (13-4 reads 0, 13-5 fills the table). So
check server_status().locality first, and read the registers only on a
GPU whose locality_sreg is true. Never read "every CTA saw 0" as
"everything ran on side 0".

The sm_side output fill gives each SM's side by %smid
(kbox_help('run_cubin.seeds')). Where locality_sreg is true it reads the
map from these registers in one short launch, and elsewhere it measures
it with a latency race; its result block's method says which. The
sm_supplemental fill gives, by %smid, 1 for a supplemental SM, so a
megakernel can hand those SMs smaller or stealable work; it exists only
where locality_sreg is true. run_cubin's place puts a buffer on one side,
and kbox_help('page_side') gives the side of any address of an unplaced
buffer.
