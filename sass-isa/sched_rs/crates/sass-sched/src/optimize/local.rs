//! Small edits to the compiler schedule. Bound the scan at every row, then
//! validate a fixed number of proposals against the entire emitted kernel.
use serde::{Deserialize, Serialize};

const WINDOW: usize = 12;
const LIMIT: usize = 6;

#[derive(Default, Deserialize, Clone)]
#[serde(default)]
pub struct Row {
    // A positive run number certifies a straight-line sequence. No movement
    // across an entry, an unknown op, a live reuse window, or a range edge.
    run: usize,
    reads: Vec<u16>,
    writes: Vec<u16>,
    alu: bool,
    load: bool,
    // The write scoreboard of a scalar load, shuffle or MUFU. Zero
    // excludes read barriers and operations with unmodelled outputs.
    result_bit: u8,
    // A four-cycle scalar float op with no barrier or hint.
    chain: bool,
    wait: u8,
    sets: u8,
    stall: u8,
    // All four register ports of a supported scalar instruction.
    ports: Option<[i16; 4]>,
}

#[derive(Serialize, Debug)]
pub struct Motion {
    // Old rows in the order to emit, covering exactly min..=max.
    order: Vec<usize>,
    // The producer to rename, up to (but excluding) its killing load.
    rename: Option<(usize, usize, u16)>,
    weave: bool,
}

#[derive(Serialize, Default)]
pub struct Plans {
    motions: Vec<Motion>,
    // The original waiter, first consumer, and one bit of the wait mask.
    waits: Vec<(usize, usize, u8)>,
    banks: Vec<(usize, u8)>,
}

fn intersects(a: &[u16], b: &[u16]) -> bool {
    a.iter().any(|r| b.contains(r))
}

// If a later load overwrites a waiting ALU's input, move that input's
// *earlier* definition to scratch. The overwrite ends the substitution on
// every path. All reads through the kill must be explicit scalar operands.
fn temporary(rows: &[Row], i: usize, j: usize) -> Option<(usize, usize, u16)> {
    let &[reg] = rows[j].writes.as_slice() else {
        return None;
    };
    if reg >= 255 || rows[j].reads.contains(&reg) {
        return None;
    }
    let mut def = None;
    for k in (j.saturating_sub(WINDOW - 1)..i).rev() {
        let r = &rows[k];
        if r.run != rows[i].run || (!r.alu && !r.load) {
            break;
        }
        if r.writes.contains(&reg) {
            if r.writes == [reg] && !r.reads.contains(&reg) {
                def = Some(k);
            }
            break;
        }
    }
    let d = def?;
    if rows[d + 1..j]
        .iter()
        .any(|r| r.writes.contains(&reg) || (!r.alu && r.reads.contains(&reg)))
    {
        return None;
    }
    Some((d, j, reg))
}

// Sink a wait past independent work. Keep the order of launches, all
// scoreboard assignments and the identity of each wait's setters.
fn overlap(rows: &[Row], i: usize) -> Option<(usize, Motion)> {
    let first = &rows[i];
    if !first.alu || first.wait == 0 || first.sets != 0 {
        return None;
    }
    let mut extra = None;
    let mut launches = 0;
    let mut saved = 0usize;
    let mut best = None;
    for j in i + 1..rows.len().min(i + WINDOW) {
        let r = &rows[j];
        if r.run != first.run
            || !(r.alu || r.load)
            || r.wait != 0
            || r.sets & first.wait != 0
            || intersects(&first.writes, &r.reads)
            || intersects(&first.writes, &r.writes)
        {
            break;
        }
        if intersects(&first.reads, &r.writes) {
            if !r.load || extra.is_some() {
                break;
            }
            let Some(rename) = temporary(rows, i, j) else {
                break;
            };
            extra = Some(rename);
        }
        let start = extra.map_or(i, |(d, _, _)| d);
        if j - start >= WINDOW {
            break;
        }
        launches += usize::from(r.load);
        saved += r.stall as usize;
        if r.load || (launches == 0 && saved >= 8) {
            let order = (start..i).chain(i + 1..=j).chain([i]).collect();
            best = Some((
                100 * launches + saved,
                Motion {
                    order,
                    rename: extra,
                    weave: false,
                },
            ));
        }
    }
    best
}

// Delay one wait without changing which operations it drains. Find the
// entire group back to a known drain, then stop at the first read or write
// of ANY pending destination. A read barrier or another setter ends the
// proof. A branch target or range edge breaks the run in both directions.
fn delay(rows: &[Row], i: usize, bit: u8) -> Option<(usize, usize)> {
    let run = rows[i].run;
    let mut pending = Vec::new();
    let mut drained = false;
    let mut begin = i;
    for k in (i.saturating_sub(WINDOW - 1)..i).rev() {
        let r = &rows[k];
        if r.run != run {
            break;
        }
        if r.sets & bit != 0 {
            if r.result_bit != bit || r.writes.len() != 1 {
                return None;
            }
            pending.push(r.writes[0]);
            begin = k;
        }
        if r.wait & bit != 0 {
            drained = true;
            break;
        }
    }
    if pending.is_empty() || !drained {
        return None;
    }
    let mut saved = 0;
    for (j, r) in rows.iter().enumerate().take(begin + WINDOW).skip(i) {
        if r.run != run || !(r.alu || r.load || r.result_bit != 0) || r.sets & bit != 0 {
            break;
        }
        if intersects(&pending, &r.reads)
            || intersects(&pending, &r.writes)
            || (j > i && r.wait & bit != 0)
        {
            return (j > i).then_some((saved, j));
        }
        saved += r.stall as usize + 100 * usize::from(r.load);
    }
    None
}

// Two serialized scalar recurrence chains can issue alternately. Check
// every inverted pair for RAW, WAR and WAW. The editor asks the scheduler
// for the actual spacing and checks the edges into and out of the window.
fn weave(rows: &[Row], i: usize) -> Option<(usize, Motion)> {
    let run = rows[i].run;
    let n = rows[i..]
        .iter()
        .take(WINDOW)
        .take_while(|r| r.run == run && r.chain)
        .count();
    for half in (3..=n / 2).rev() {
        let left = &rows[i..i + half];
        let right = &rows[i + half..i + 2 * half];
        if [left, right]
            .iter()
            .any(|s| s.windows(2).any(|w| !intersects(&w[0].writes, &w[1].reads)))
        {
            continue;
        }
        if right.iter().enumerate().any(|(q, b)| {
            left[q + 1..].iter().any(|a| {
                intersects(&a.writes, &b.reads)
                    || intersects(&b.writes, &a.reads)
                    || intersects(&b.writes, &a.writes)
            })
        }) {
            continue;
        }
        let order = (i..i + half).flat_map(|j| [j, j + half]).collect();
        return Some((
            half * 4,
            Motion {
                order,
                rename: None,
                weave: true,
            },
        ));
    }
    None
}

// Each read is one distinct register. Only propose a hint that removes a
// read from a busiest bank in the immediate consumer. The editor intersects
// this mask with schema legality, the yield rule and cache liveness.
fn bank(a: &Row, b: &Row) -> u8 {
    let (Some(prev), Some(next)) = (a.ports, b.ports) else {
        return 0;
    };
    let mut mask = 0;
    for (slot, &reg) in next.iter().enumerate() {
        if reg >= 0
            && prev[slot] == reg
            && !a.writes.contains(&(reg as u16))
            && next.iter().filter(|&&x| x == reg).count() == 1
            && next.iter().any(|&x| x >= 0 && x != reg && x % 2 == reg % 2)
        {
            mask |= 1 << slot;
        }
    }
    mask
}

/// An unpredicated LDG.E (destination, descriptor, address, byte offset).
pub type Load = Option<(u16, u16, u16, i32)>;

// Prefer the widest group, then the earliest. Stop at the editor's trial
// limit instead of materializing and sorting every overlapping subrange.
pub fn groups(rows: &[Load]) -> Vec<(usize, usize)> {
    [16, 12, 8, 4]
        .into_iter()
        .flat_map(|n| {
            rows.windows(n)
                .enumerate()
                .filter(|(_, w)| group(w))
                .map(move |(i, _)| (i, n))
        })
        .take(32)
        .collect()
}

fn group(rows: &[Load]) -> bool {
    let Some((_, desc, addr, _)) = rows[0] else {
        return false;
    };
    let n = rows.len();
    let mut regs = [false; 255];
    let mut offsets = [0i32; 16];
    for (k, &r) in rows.iter().enumerate() {
        let Some((dst, d, a, off)) = r else {
            return false;
        };
        if d != desc
            || a != addr
            || dst >= 255
            || regs[dst as usize]
            || (k + 1 < n && (dst == addr || dst == addr.saturating_add(1)))
        {
            return false;
        }
        regs[dst as usize] = true;
        offsets[k] = off;
    }
    offsets[..n].sort_unstable();
    offsets[..n]
        .windows(2)
        .all(|w| w[0].checked_add(4) == Some(w[1]))
}

fn best<T>(candidates: impl Iterator<Item = (usize, T)>) -> Vec<T> {
    let mut top = Vec::with_capacity(LIMIT + 1);
    for item in candidates {
        let pos = top.partition_point(|&(score, _)| score >= item.0);
        if pos < LIMIT {
            top.insert(pos, item);
            top.truncate(LIMIT);
        }
    }
    top.into_iter().map(|(_, item)| item).collect()
}

pub fn propose(rows: &[Row]) -> Plans {
    let runs = rows.iter().enumerate().filter(|(_, r)| r.run != 0);
    let motions = best(
        runs.clone()
            .flat_map(|(i, _)| [overlap(rows, i), weave(rows, i)])
            .flatten(),
    );
    let waits = best(runs.filter(|(_, r)| r.wait != 0).flat_map(|(i, r)| {
        (0..6).filter_map(move |b| {
            let bit = 1 << b;
            if r.wait & bit == 0 {
                return None;
            }
            let (score, j) = delay(rows, i, bit)?;
            Some((score, (i, j, bit)))
        })
    }));
    let banks = rows
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| {
            let mask = bank(&w[0], &w[1]);
            (mask != 0).then_some((i, mask))
        })
        .collect();
    Plans {
        motions,
        waits,
        banks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_copy_can_expose_parallel_loads() {
        let l = Row {
            run: 1,
            load: true,
            sets: 1,
            writes: vec![4],
            ..Default::default()
        };
        let a = Row {
            run: 1,
            alu: true,
            wait: 1,
            reads: vec![4],
            writes: vec![8],
            ..Default::default()
        };
        let mut rows = [l.clone(), a, Row { sets: 2, ..l }];
        let p = propose(&rows);
        assert_eq!(p.motions[0].order, [0, 2, 1]);
        assert_eq!(p.motions[0].rename, Some((0, 2, 4)));
        rows[2].sets = 1;
        assert!(propose(&rows).motions.is_empty());
        rows[2].sets = 2;
        rows[2].reads.push(8);
        assert!(propose(&rows).motions.is_empty());
    }
    #[test]
    fn wait_moves_only_past_independent_rows_with_a_known_previous_drain() {
        let drain = Row {
            run: 1,
            wait: 1,
            ..Default::default()
        };
        let load = Row {
            run: 1,
            load: true,
            result_bit: 1,
            sets: 1,
            writes: vec![4],
            ..Default::default()
        };
        let second = Row {
            wait: 1,
            sets: 2,
            result_bit: 2,
            writes: vec![5],
            ..load.clone()
        };
        let use_first = Row {
            run: 1,
            alu: true,
            reads: vec![4],
            ..Default::default()
        };
        let mut rows = [drain, load, second, use_first];
        assert_eq!(propose(&rows).waits, [(2, 3, 1)]);
        rows[2].reads.push(4);
        assert!(propose(&rows).waits.is_empty());
        rows[2].reads.clear();
        rows[1].result_bit = 0;
        assert!(propose(&rows).waits.is_empty());
        rows[1].result_bit = 1;
        rows[0].run = 0;
        assert!(propose(&rows).waits.is_empty());
    }

    #[test]
    fn vector_needs_one_address_and_every_word() {
        let mut rows: Vec<_> = (0..8)
            .rev()
            .map(|i| Some((8 + i, 4, 2, 4 * i as i32)))
            .collect();
        assert_eq!(groups(&rows)[0], (0, 8));
        for bad in [
            (1, 4, 2, 4),
            (1, 5, 2, 28),
            (1, 4, 6, 28),
            (2, 4, 2, 28),
            (8, 4, 2, 28),
        ] {
            rows[0] = Some(bad);
            assert!(!groups(&rows).contains(&(0, 8)));
        }
    }
    #[test]
    fn load_search_stops_at_the_first_32_widest_groups() {
        let loads: Vec<_> = (0..128)
            .map(|i| Some((8 + i, 4, 2, 4 * i as i32)))
            .collect();
        assert_eq!(groups(&loads), (0..32).map(|i| (i, 16)).collect::<Vec<_>>());
    }

    #[test]
    fn bank_needs_a_distinct_same_parity_read() {
        let row = |p| Row {
            ports: Some(p),
            ..Default::default()
        };
        let a = row([2, 3, 4, -1]);
        assert_eq!(bank(&a, &row([2, 7, 6, -1])), 1);
        assert_eq!(bank(&a, &row([2, 7, 2, -1])), 0);
        assert_eq!(bank(&a, &row([2, 7, -1, -1])), 0);
    }
}
