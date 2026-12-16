disassemble_kernel returns compiler codegen for each kernel
source: ``include_ptx`` / ``include_sass`` (both default true)
pick the texts. Where it runs: on a local-GPU server, on that
host at any tier (target_arch picks the arch, default the served
GPU's), but a network server whose operator turned the include
jail off takes no source; on the Modal backend, a CPU
compile container, admin only. capabilities.disassemble_kernel
says which you have.
Without it, any tier can use: sass_analyze (a cubin's SASS, here,
when capabilities.sass_analyze is true: it needs nvdisasm on this
server), return_compiled (below; it sends a source, so not to
that jail-off network server), or the KernelScope MCP tool
sass_textedit {name, function, dump_only: true} (a built kernel's
SASS rows).

The SASS of a kernel you RUN: a run_cubin / run_cubin_batch item
built from kernel_source takes return_compiled: {cubin: true,
sass: 'spans' | 'plain', resources: true}; the result's
``compiled`` block carries the bytes ({data_z64, sha256}, usable
as a cubins[i] entry; past 1 MiB of base64 per block, or over the
10 MiB cubin cap, head + sha256 + bytes with a `capped` marker),
the SASS with one control span per row
([0x90] {S13 Y W- R- B-} ISETP ...; Y = may yield), and
cuobjdump's register/stack/shared/local usage. It rides the
error envelope too, so a kernel that faults still shows its SASS.
kbox_help('run_cubin.result') has the block's schema.

Response: ``{source_sha16, sm_arch, ptx_text?, sass_text?,
ptx_bytes?, sass_bytes?, ptx_truncated?, sass_truncated?,
hints: {ptx_markers?, sass_markers?, sass_instruction_count,
maxnreg?, registers?, spill_stores?}, viewer_url?, ...}``.

``viewer_url`` is OPTIONAL and present only when the operator
sets ``KBOX_MCP_VIEWER_BASE_URL`` (an operator setting): a
``<base>#kernel=<source_sha16>`` deep-link into the separate
kernelscope SASS/register viewer. Omitted entirely when the
env var is unset — never a placeholder URL.

Markers are the headline 'did the compiler do what I wanted?'
check. SASS markers are authoritative (post-ptxas):
  uses_hmma/imma/qmma/dmma/bmma — tensor cores (per precision)
  uses_wgmma                    — Hopper warp-group async TC
  uses_tcgen05                  — Blackwell TC
  uses_ldsm                     — ldmatrix shared->reg
  uses_ldgsts                   — cp.async global->shared
  uses_local_mem                — register spills (LDL/STL!)
  uses_bar_sync                 — __syncthreads
Server caches both PTX and SASS in kbox-disasm-cache (Modal
Dict) so repeat queries skip nvdisasm.

Source-line annotation (opt-in, off by default):
  Pass ``source_map=True`` on disassemble_kernel.
  The server runs nvdisasm with
  ``--print-line-info`` (cubins are already compiled with
  ``--generate-line-info``) and folds your source text into
  the SASS to add two fields:
    sass_source_map: list of {addr, src_line, src_text,
                     filename, sass_count, src_col?} blocks,
                     one per contiguous SASS region attributed
                     to a single source line. ``addr`` is the
                     PC of the first instruction in the block.
    sass_source_annotated: SASS text where each transition to a
                     new source line is preceded by a header
                     ``// === kernel.cu:42  acc[i] = ...; ===``
                     so a human reading the SASS sees the
                     source it came from inline.
  A block carries src_text only when the compile's PTX ties it
  to your source: it names your file (<compile dir>/kernel.cu)
  at a line that no inline asm statement numbered. Code inlined
  from a header (a helper .h) keeps that header's filename and
  line with no text, and so do rows of a multi-line inline asm
  string (cuda_fp16's hexp, say), whose line numbers count the
  asm's lines. When no block can be tied (no PTX, say, on a
  cache hit that kept none), ``sass_source_text_unavailable``
  gives the reason.
  When the cubin lacks line info (legacy / stripped / no
  --generate-line-info), surfaces ``sass_source_map_unavailable``
  with the reason. Caps: source_map at 200 blocks (overflow
  flagged via sass_source_map_truncated +
  sass_source_map_overflow); annotated SASS truncates at the
  same 1 MiB limit as ``sass_text``.
