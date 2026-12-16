//! Schema-driven binary compiler and direct `u128 -> TypedInst` SASS decoder.

pub mod compiler;
pub mod ctl_legality;
pub mod decoder;
pub mod when;

pub use compiler::{load_or_compile_schema, CompiledSchema, SchemaError};
pub use ctl_legality::{check_basic_invariants, CompiledControlLegality, ControlViolation};
pub use decoder::{decode_inst, has_bare_const_operand, rw_synth_form_for_inst, DecodeError};
pub use when::{bit_field, field_value, width_mask};

use sass_ir::TypedInst;
use std::path::Path;

/// Decode an entire sequence of 128-bit instruction words, at `addrs` (one per word) or else at a
/// 16-byte stride from 0.
pub fn decode_stream(
    schema: &CompiledSchema,
    words: &[u128],
    addrs: Option<&[u64]>,
    check_control_legality: bool,
) -> Result<Vec<TypedInst>, DecodeError> {
    if let Some(a) = addrs.filter(|a| a.len() != words.len()) {
        return Err(DecodeError::AddressCount {
            words: words.len(),
            addrs: a.len(),
        });
    }
    let mut out = Vec::with_capacity(words.len());
    for (i, &ic) in words.iter().enumerate() {
        let addr = addrs.map_or(i as u64 * 16, |a| a[i]);
        out.push(decode_inst(
            schema,
            i as u32,
            addr,
            ic,
            check_control_legality,
        )?);
    }
    Ok(out)
}

/// Convenience helper locating `<repo>/sass-isa/schemas/<arch>`.
pub fn arch_schema_dir(schemas_root: &Path, arch: sass_ir::Arch) -> std::path::PathBuf {
    schemas_root.join(arch.as_str())
}
