//! The `sass` binary's allocator, with a cap on growth that only a template's child sets.
//!
//! A child of `sass template` may allocate at most a fixed number of bytes over what it inherited,
//! so one person's request cannot spend the box's memory. The cap is counted here and not by an
//! address-space limit, because mimalloc reserves address space in large blocks before it uses
//! them. Without a cap (every other use of the binary) an allocation costs one extra relaxed load.
//!
//! In `sass serve` it also zeroes every block before it frees it (#6040). A `sass serve` that a
//! guest's worker keeps answers one visitor after another, and neither glibc nor mimalloc clears
//! a freed block, so a copy of a request or a reply stayed readable in the process until some
//! later allocation happened to reuse its block. `realloc` then never goes to the inner
//! allocator, for the same reason: that may free the old block with its bytes in it. The other
//! subcommands see no visitor, and a template's child is one person's own engine under a kernel
//! limit that a second block per `realloc` would spend, so they free and grow as before, at the
//! cost of one more relaxed load.

use std::alloc::{GlobalAlloc, Layout};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering::Relaxed};

/// Whether a block is zeroed before it is freed.
static WIPE: AtomicBool = AtomicBool::new(false);

/// From now on every block is zeroed before it is freed. `sass serve` calls it before it reads
/// its first request, so nothing a visitor sent is ever freed without it.
pub fn wipe_freed() {
    WIPE.store(true, Relaxed);
}

/// Whether `wipe_freed` was called.
pub fn wiping() -> bool {
    WIPE.load(Relaxed)
}

/// The allocator under the cap and the wipe.
// musl's own malloc makes schema loading and assembling 25-80% slower.
#[cfg(target_env = "musl")]
pub type Inner = mimalloc::MiMalloc;
#[cfg(target_env = "musl")]
const INNER: Inner = mimalloc::MiMalloc;
#[cfg(not(target_env = "musl"))]
pub type Inner = std::alloc::System;
#[cfg(not(target_env = "musl"))]
const INNER: Inner = std::alloc::System;

#[cfg(target_os = "linux")]
extern "C" {
    // glibc 2.25 and musl 1.1.20 have it. Unlike memset, a call to it before a free is never
    // removed as a dead store.
    fn explicit_bzero(s: *mut std::ffi::c_void, n: usize);
}

/// Zero `bytes` bytes at `ptr`, in a way the compiler does not remove when a free follows.
///
/// # Safety
/// `ptr` must be valid for writes of `bytes` bytes.
#[inline]
pub unsafe fn wipe(ptr: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    explicit_bzero(ptr.cast(), bytes);
    #[cfg(not(target_os = "linux"))]
    {
        std::ptr::write_bytes(ptr, 0, bytes);
        std::hint::black_box(ptr);
    }
}

/// Exit status of a process that allocated past its cap.
pub const OVER_CAP_EXIT: i32 = 77;

/// Bytes the process may grow by since `cap_growth`; 0 means no cap. Growth is net: memory the
/// process held before and frees after counts as room.
static CAP: AtomicUsize = AtomicUsize::new(0);
/// Bytes allocated minus bytes freed since `cap_growth`.
static GROWN: AtomicIsize = AtomicIsize::new(0);

/// From now on the process exits with `OVER_CAP_EXIT` once it holds `bytes` more than it does now.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn cap_growth(bytes: usize) {
    GROWN.store(0, Relaxed);
    CAP.store(bytes, Relaxed);
}

#[inline]
fn charge(bytes: usize) {
    let cap = CAP.load(Relaxed);
    // Compared without a sum, so that no size, however large, wraps past the cap.
    if cap != 0 && (bytes > cap || GROWN.fetch_add(bytes as isize, Relaxed) > (cap - bytes) as isize) {
        // Exit at once and without unwinding: a panic or an abort would allocate again.
        #[cfg(unix)]
        unsafe {
            libc::_exit(OVER_CAP_EXIT)
        }
        #[cfg(not(unix))]
        std::process::abort()
    }
}

#[inline]
fn refund(bytes: usize) {
    if CAP.load(Relaxed) != 0 {
        GROWN.fetch_sub(bytes as isize, Relaxed);
    }
}

/// The binary's allocator: `A` under the cap, and once `wipe_freed` was called, with every block
/// zeroed before it is freed. The tests put an allocator of their own under it, which looks at
/// each block it is asked to free.
pub struct Capped<A = Inner>(pub A);

impl Capped {
    pub const fn new() -> Self {
        Capped(INNER)
    }
}

/// What the inner allocator returned, with the charge taken back if it had no memory.
#[inline]
fn charged(ptr: *mut u8, bytes: usize) -> *mut u8 {
    if ptr.is_null() {
        refund(bytes);
    }
    ptr
}

impl<A: GlobalAlloc> Capped<A> {
    /// The block at `ptr` with `new_size` bytes, or null with the old block untouched when the
    /// inner allocator has no memory. While blocks are zeroed this is never the inner `realloc`,
    /// which may move the block and free the old one with its bytes in it: it is a new block,
    /// with the old one zeroed and freed.
    #[inline]
    unsafe fn resized(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !WIPE.load(Relaxed) {
            return self.0.realloc(ptr, layout, new_size);
        }
        // SAFETY: `realloc`'s caller promises that `new_size`, rounded up to the alignment,
        // fits a layout.
        let new = self.0.alloc(Layout::from_size_align_unchecked(new_size, layout.align()));
        if !new.is_null() {
            std::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
            wipe(ptr, layout.size());
            self.0.dealloc(ptr, layout);
        }
        new
    }
}

unsafe impl<A: GlobalAlloc> GlobalAlloc for Capped<A> {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        charge(layout.size());
        charged(self.0.alloc(layout), layout.size())
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        charge(layout.size());
        charged(self.0.alloc_zeroed(layout), layout.size())
    }
    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if WIPE.load(Relaxed) {
            wipe(ptr, layout.size());
        }
        self.0.dealloc(ptr, layout);
        refund(layout.size());
    }
    /// Growth is charged before the new size is asked for, so the cap acts before the memory
    /// exists, and taken back if there is none. A shrink is refunded only once it has happened.
    /// The cap counts the block's size before and after, and not the moment in which a zeroed
    /// move holds both blocks.
    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size >= layout.size() {
            charge(new_size - layout.size());
            return charged(self.resized(ptr, layout, new_size), new_size - layout.size());
        }
        let new = self.resized(ptr, layout, new_size);
        if !new.is_null() {
            refund(layout.size() - new_size);
        }
        new
    }
}
