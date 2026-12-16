use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SASS_ASM_STATS").map_or(false, |v| v == "1"))
}

/// `SASS_ASM_TRACE=1`, read once.
pub fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("SASS_ASM_TRACE").map_or(false, |v| v == "1"))
}

/// Success-position histogram (candidate index the winner sat at; 129 = Err).
pub static POS_HIST: [AtomicU64; 130] = [const { AtomicU64::new(0) }; 130];
/// Candidates that reached the expensive phase (repair/decode-gate).
pub static EXPENSIVE: AtomicU64 = AtomicU64::new(0);
/// Expensive candidates rejected by the canonical-decode gate.
pub static GATE_FAIL: AtomicU64 = AtomicU64::new(0);
/// Canonical-twin yield: parked, superseded, returned, skipped.
pub static YIELD_PARKED: AtomicU64 = AtomicU64::new(0);
pub static YIELD_SUPERSEDED: AtomicU64 = AtomicU64::new(0);
pub static YIELD_RETURNED: AtomicU64 = AtomicU64::new(0);
pub static YIELD_SKIPPED_STRICT: AtomicU64 = AtomicU64::new(0);
/// Elided acceptances rebuilt through their full spelling: moved, same, refused.
pub static ELIDED_REBUILT_MOVED: AtomicU64 = AtomicU64::new(0);
pub static ELIDED_REBUILT_SAME: AtomicU64 = AtomicU64::new(0);
pub static ELIDED_REBUILT_REFUSED: AtomicU64 = AtomicU64::new(0);
/// PASS 6: scans asked, outside-words cached, words decoded, head refusals.
pub static JW_ASKS: AtomicU64 = AtomicU64::new(0);
pub static JW_DECODES: AtomicU64 = AtomicU64::new(0);
pub static JW_HEAD_REJECTS: AtomicU64 = AtomicU64::new(0);
pub static JW_WORDS: AtomicU64 = AtomicU64::new(0);
pub static OPMODS_HIT: AtomicU64 = AtomicU64::new(0);
pub static OPMODS_MISS: AtomicU64 = AtomicU64::new(0);
pub static OPMODS_OFF: AtomicU64 = AtomicU64::new(0);

static BY_VK: OnceLock<Mutex<HashMap<String, [u64; 2]>>> = OnceLock::new();

/// slot 0 = expensive attempts, slot 1 = wins at position > 8.
pub fn bump_vk(vk: &str, slot: usize) {
    let m = BY_VK.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = m.lock().unwrap();
    g.entry(vk.to_string()).or_insert([0, 0])[slot] += 1;
}

pub fn dump() -> String {
    let mut out = String::new();
    let tot: u64 = POS_HIST.iter().map(|a| a.load(Ordering::Relaxed)).sum();
    out.push_str(&format!(
        "[asm-stats] assembles={} expensive_cands={} gate_fails={}\n",
        tot,
        EXPENSIVE.load(Ordering::Relaxed),
        GATE_FAIL.load(Ordering::Relaxed)
    ));
    let jw = JW_ASKS.load(Ordering::Relaxed);
    if jw > 0 {
        out.push_str(&format!(
            "[asm-stats] pass6: family scans={} cached words={} candidate decodes={} \
             head rejects={}\n",
            jw,
            JW_WORDS.load(Ordering::Relaxed),
            JW_DECODES.load(Ordering::Relaxed),
            JW_HEAD_REJECTS.load(Ordering::Relaxed)
        ));
    }
    out.push_str(&format!(
        "[asm-stats] encode_op_mods: memo hits={} misses={} unarmed={}\n",
        OPMODS_HIT.load(Ordering::Relaxed),
        OPMODS_MISS.load(Ordering::Relaxed),
        OPMODS_OFF.load(Ordering::Relaxed)
    ));
    let yp = YIELD_PARKED.load(Ordering::Relaxed);
    if yp > 0 {
        out.push_str(&format!(
            "[asm-stats] yield: parked={} superseded={} returned={} skipped_strict={}\n",
            yp,
            YIELD_SUPERSEDED.load(Ordering::Relaxed),
            YIELD_RETURNED.load(Ordering::Relaxed),
            YIELD_SKIPPED_STRICT.load(Ordering::Relaxed)
        ));
    }
    let (em, es, er) = (
        ELIDED_REBUILT_MOVED.load(Ordering::Relaxed),
        ELIDED_REBUILT_SAME.load(Ordering::Relaxed),
        ELIDED_REBUILT_REFUSED.load(Ordering::Relaxed),
    );
    if em + es + er > 0 {
        out.push_str(&format!(
            "[asm-stats] elided rebuilt through the full spelling: moved={} same={} refused={}\n",
            em, es, er
        ));
    }
    out.push_str("[asm-stats] success-position histogram (pos:count):");
    for (i, a) in POS_HIST.iter().enumerate() {
        let c = a.load(Ordering::Relaxed);
        if c > 0 {
            out.push_str(&format!(" {}:{}", i, c));
        }
    }
    out.push('\n');
    if let Some(m) = BY_VK.get() {
        let g = m.lock().unwrap();
        let mut rows: Vec<(&String, &[u64; 2])> = g.iter().collect();
        rows.sort_by_key(|(_, v)| std::cmp::Reverse(v[0]));
        out.push_str("[asm-stats] top expensive-attempt variants (vk expensive wins>8):\n");
        for (vk, v) in rows.into_iter().take(25) {
            out.push_str(&format!("    {} {} {}\n", vk, v[0], v[1]));
        }
    }
    out
}
