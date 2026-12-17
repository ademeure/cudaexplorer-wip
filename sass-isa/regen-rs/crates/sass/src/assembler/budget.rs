//! Per-row search budget: a thread-local deadline, or a `sass template` child's
//! spent mark, that candidate plans and repair searches check. Past
//! it, the call returns [`AssembleError::budget`](super::AssembleError::budget)
//! and never a word, since an abandoned repair may have steered the search: the
//! row is unmeasured, neither pass nor failure. Without a deadline a check is
//! one thread-local read.
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

thread_local! {
    static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
    // Atomic, because a signal handler writes it under the code that reads it.
    static SPENT: AtomicBool = const { AtomicBool::new(false) };
}

/// Mark this thread's budget spent, or not, whatever its deadline says, and return the mark it
/// had. A child of `sass template` bounds a request by CPU time: its alarm's handler sets the
/// mark, so this must stay safe to call from a signal handler (one atomic swap on a
/// thread-local that needs no initialisation).
pub fn mark_spent(spent: bool) -> bool {
    SPENT.with(|c| c.swap(spent, Relaxed))
}

/// Run `f` with row deadline `d` (`None` = unbounded), restoring the previous one
/// even on panic.
pub fn with_row_deadline<T>(d: Option<Instant>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Instant>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DEADLINE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(DEADLINE.with(|c| c.replace(d)));
    f()
}

/// The budget is marked spent or the row deadline has passed (reads the clock only when one
/// is set).
#[inline]
pub fn expired() -> bool {
    SPENT.with(|c| c.load(Relaxed)) || DEADLINE.with(|c| c.get()).is_some_and(|d| Instant::now() >= d)
}

/// Hot loops check every `EVERY`th iteration.
pub const EVERY: usize = 64;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn no_deadline_never_expires_and_a_deadline_is_restored() {
        assert!(!expired());
        let past = Instant::now();
        let inner = with_row_deadline(Some(past), || {
            let nested = with_row_deadline(None, expired);
            (expired(), nested)
        });
        assert_eq!(inner, (true, false));
        assert!(!expired(), "the deadline is restored after the row");
        let future = Instant::now() + Duration::from_secs(3600);
        assert!(!with_row_deadline(Some(future), expired));
        let r = std::panic::catch_unwind(|| with_row_deadline(Some(past), || panic!("row")));
        assert!(r.is_err());
        assert!(!expired(), "restored after a panic too");
        assert!(!mark_spent(true));
        assert!(expired() && with_row_deadline(Some(future), expired), "a spent mark outranks a deadline");
        assert!(mark_spent(false));
        assert!(!expired());
    }
}
