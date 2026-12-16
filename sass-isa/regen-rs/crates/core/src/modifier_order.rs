//! The mnemonic-keyed modifier-order fallback table.
//!
//! The decoder consults `schema["_modifier_order"]` when a variant has no
//! per-variant `modifier_order`. Schemas that do not embed the table get it
//! injected from `tools/modifier_order.json` at load time.

use serde_json::Value;

/// Inject `tools/modifier_order.json` (the mnemonic-keyed fallback
/// table) under `schema["_modifier_order"]`. The decoder consults this
/// as a fallback when a variant has no per-variant `modifier_order`.
/// Mirrors what `parity_decoder.rs` does. Returns Ok(()) even if the
/// JSON file is absent (then no fallback is injected).
pub fn inject_modifier_order(schema: &mut Value, json_path: &std::path::Path) -> std::io::Result<()> {
    let bytes = match std::fs::read(json_path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let order: Value = serde_json::from_slice(&bytes)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if let Some(obj) = schema.as_object_mut() {
        obj.insert("_modifier_order".to_string(), order);
    }
    Ok(())
}
