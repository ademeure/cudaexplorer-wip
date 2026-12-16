//! regen-sass — the shared SASS text-grammar crate.
//!
//! [`parser`] parses SM75–SM120a SASS instruction text.
//!
//! [`assembler`] is the free-form text assembler over `schema.json`. It shares
//! the parser above and `regen-core`'s decoder/resolver for the fail-closed
//! canonical-decode gate.
//!
//! [`structural`] classifies a render delta as structural or flag-only
//! (`classify_render_delta`), shared by the seedgen probe paths and the
//! Gen-2 learners.
pub mod assembler;
pub mod parser;
pub mod structural;
