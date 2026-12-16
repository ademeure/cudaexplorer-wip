//! The floor answers that one solve keeps.

use crate::{FloorQuery, TimingDb, TimingQueryOpts};
use ahash::AHashMap;
use sass_ir::{Access, TypedInst};
use std::cell::RefCell;

/// The most answers a memo keeps, a few tens of MB. Past it, a floor is worked out every time it is asked, so a kernel
/// with very many live pairs (a long run of zero stalls that keeps old writes open) costs time, not memory.
const MAX_KEPT: usize = 1 << 18;

/// Floor answers of one `TimingDb` over one list of rows, good for as long as the rows change in nothing but their
/// control words.
///
/// A solver checks the same kernel again after each raise of a stall, and one check asks the same floors on every pass
/// over the blocks. An answer is a function of the two rows, the two operands, `clean` and the options. Of the control
/// words it reads one thing, whether the producer sets a write barrier (`write_bar != 7`, in `guard.rs` and
/// `query_raw.rs`), and the key holds that. The memo borrows the database for its whole life, so the tables cannot
/// change under the answers it keeps.
///
/// A build with debug assertions works out a kept answer again each time it uses one, and panics where the two differ.
/// The crates' own tests run in release, which turns that off, so run them with
/// `CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true` after a change to what a floor reads.
pub struct FloorMemo<'db> {
    db: &'db TimingDb,
    kept: RefCell<AHashMap<FloorKey, FloorQuery>>,
}

/// A row by its index in the memo's list.
pub type Row<'a> = (u32, &'a TypedInst);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Window {
    Raw,
    Waw,
    War,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FloorKey {
    window: Window,
    rows: (u32, u32),
    operands: (Access, Access),
    clean: bool,
    sets_write_barrier: bool,
    opts: TimingQueryOpts,
}

impl<'db> FloorMemo<'db> {
    pub fn new(db: &'db TimingDb) -> Self {
        Self { db, kept: RefCell::default() }
    }

    /// The database whose answers this memo keeps.
    pub fn db(&self) -> &'db TimingDb {
        self.db
    }

    /// `TimingDb::query_raw_with_opts`, kept.
    pub fn raw(&self, prod: Row, def: &Access, cons: Row, use_: &Access, clean: bool, opts: TimingQueryOpts) -> FloorQuery {
        self.kept(Window::Raw, prod, def, cons, use_, clean, opts, || {
            self.db.query_raw_with_opts(prod.1, def, cons.1, use_, clean, opts)
        })
    }

    /// `TimingDb::query_waw_with_opts`, kept.
    pub fn waw(&self, prod: Row, def: &Access, cons: Row, def2: &Access, clean: bool, opts: TimingQueryOpts) -> FloorQuery {
        self.kept(Window::Waw, prod, def, cons, def2, clean, opts, || {
            self.db.query_waw_with_opts(prod.1, def, cons.1, def2, clean, opts)
        })
    }

    /// `TimingDb::query_war_with_opts`, kept.
    pub fn war(&self, reader: Row, use_: &Access, cons: Row, def: &Access, clean: bool, opts: TimingQueryOpts) -> FloorQuery {
        self.kept(Window::War, reader, use_, cons, def, clean, opts, || {
            self.db.query_war_with_opts(reader.1, use_, cons.1, def, clean, opts)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn kept(
        &self,
        window: Window,
        prod: Row,
        prod_operand: &Access,
        cons: Row,
        cons_operand: &Access,
        clean: bool,
        opts: TimingQueryOpts,
        ask: impl Fn() -> FloorQuery,
    ) -> FloorQuery {
        let key = FloorKey {
            window,
            rows: (prod.0, cons.0),
            operands: (*prod_operand, *cons_operand),
            clean,
            sets_write_barrier: prod.1.ctrl.write_bar != 7,
            opts,
        };
        if let Some(&answer) = self.kept.borrow().get(&key) {
            debug_assert_eq!(answer, ask(), "a kept floor is no function of its key: {key:?}");
            return answer;
        }
        let answer = ask();
        let mut kept = self.kept.borrow_mut();
        if kept.len() < MAX_KEPT {
            kept.insert(key, answer);
        }
        answer
    }
}
