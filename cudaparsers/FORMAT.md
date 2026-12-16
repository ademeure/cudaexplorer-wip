# CUDA binary layout in this parser

These notes describe the [Rust implementation](src/).
Use them with the [editor](TOOLCHAIN.md) when inspecting a specific binary.

1. **ELF sections.** A cubin is an ELF object. Its sections hold code, data,
   symbols and metadata. Use the section table to locate them.
2. **Instructions.** The editor maps 16-byte instructions in the kernel's
   text section. The first instruction has offset zero within that section.
3. **Metadata.** `.nv.info` holds module records. `.nv.info.<kernel>`
   contains records for a single kernel. Some records refer to symbols and
   others to offsets in the kernel body.
4. **Parameters.** The [parameter decoders](src/nvinfo.rs)
   read a 32-bit index, a 16-bit ordinal and a 16-bit byte offset. The last
   32 bits of the 12-byte record depend on its kind. For `KPARAM_INFO`,
   bits 0–7 encode log alignment, 8–11 the address space, 12–16 the constant
   bank, 17 the non-constant-bank flag and 18–31 the byte count. For
   `KPARAM_INFO_V2`, bits 0–15 encode the byte count, 16–23 log alignment,
   24–27 the address space and 28–31 reserved data.
5. **Relocations.** Moving an instruction may also move a relocation site.
   The location of that site and the target it refers to are separate fields.
6. **Debug data.** CUDA source mappings can occur in both `.debug_line`
   and `.nv_debug_line_sass`. Check these after rewriting code.
7. **Fatbins.** A fatbin can contain multiple cubins and PTX entries. The
   [fatbin parser](src/fatbin.rs) can replace an ELF entry
   while preserving the others. Editing a compressed entry requires a
   compatible writer. This build can write Zstandard entries and declines
   edits that require an LZ4 compressor.
