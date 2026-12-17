//! The schema the fuzz targets run against: SASS_FUZZ_SCHEMA, or the repo's sm_120a schema.

pub fn load() -> &'static serde_json::Value {
    let path = std::env::var("SASS_FUZZ_SCHEMA").unwrap_or_else(|_| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../schemas/sm_120a/schema.json").to_string()
    });
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    Box::leak(Box::new(serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {path}: {e}"))))
}
