//! CUDA Explorer can compile for targets for which this assembler ships no ISA.
use anyhow::{ensure, Result};
use serde_json::Value;

pub fn check_target(arch: &str) -> Result<()> {
    let name = arch.trim().to_ascii_lowercase();
    let digits = name
        .strip_prefix("compute")
        .or_else(|| name.strip_prefix("sm"))
        .unwrap_or(&name)
        .trim_start_matches('_')
        .trim_start_matches('0')
        .trim_end_matches(['a', 'f']);
    ensure!(
        digits != "107",
        "Vera Rubin (sm_107a) supports CUDA compilation only. SASS requires hardware validation."
    );
    Ok(())
}

pub fn check_schema(schema: &Value) -> Result<()> {
    for field in [schema.get("arch"), schema.pointer("/_meta/arch")]
        .into_iter()
        .flatten()
    {
        if let Some(name) = field.as_str() {
            check_target(name)?;
        } else if let Some(sm) = field.as_u64() {
            check_target(&sm.to_string())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn both_arch_fields_count() {
        for target in ["SM107", "sm_107a", "compute_107f", "0107"] {
            assert!(check_schema(&json!({"arch": target})).is_err());
            assert!(check_schema(&json!({"arch": "sm_120a", "_meta": {"arch": target}})).is_err());
        }
        assert!(check_schema(&json!({"arch": 107})).is_err());
        assert!(check_schema(&json!({"arch": "SM103a"})).is_ok());
    }
}
