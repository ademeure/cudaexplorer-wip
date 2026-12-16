//! Bounded search for the editor. This proposes permutations, never control words.
//! The caller supplies pair floors, widths, scoreboard coverage edges and sink needs
//! from the same tables it uses to check a hand edit.
use serde::{Deserialize, Serialize};
use std::{cmp::Reverse, collections::BinaryHeap};

pub mod cleanup;
pub mod local;

pub use crate::yield_reuse::ReuseSynthesis;

#[derive(Deserialize, Default, Clone)]
pub struct Row {
    /// Successor, minimum issue distance, estimated additional readiness constraint
    /// (a variable result or a scoreboard release, measured from issue),
    /// and its miss-case value. A load miss delays a write, never a read release.
    edges: Vec<(usize, u32, u32, u32)>,
    stall: u8,
    sink: u16,
    latency: u16,
    /// Single-word source registers indexed by physical operand port. -1 means absent.
    ports: [i16; 4],
    /// A measured register-only instruction behind BAR.SYNC.DEFER_BLOCKING.
    passes: bool,
    /// A load or tensor launch to expedite, including address generation via height.
    launch: bool,
    /// A TMA or tcgen05 operation with no local register consumer.
    asynchronous: bool,
}

#[derive(Deserialize)]
pub struct Run {
    rows: Vec<Row>,
    effort: u8,
    deferred: bool,
}

#[derive(Serialize, Debug)]
pub struct Proposal {
    order: Vec<usize>,
    stalls: Vec<u32>,
    base_cycles: u64,
    base_miss_cycles: u64,
    cycles: u64,
    miss_cycles: u64,
    hits: u32,
    overlap: u32,
    launch_cost: u64,
}

fn hits(a: &Row, b: &Row) -> u32 {
    a.ports
        .iter()
        .zip(b.ports)
        .filter(|(x, y)| **x >= 0 && **x == *y)
        .count() as u32
}

impl Proposal {
    fn price(&self) -> (u64, u64, Reverse<u32>, u64, Reverse<u32>) {
        (
            self.cycles,
            self.miss_cycles,
            Reverse(self.overlap),
            self.launch_cost,
            Reverse(self.hits),
        )
    }
}

impl Run {
    pub fn search(&self) -> Result<Option<Proposal>, String> {
        let n = self.rows.len();
        if n == 0 || self.effort > 2 {
            return Err("invalid optimizer run".into());
        }
        let mut preds = vec![0usize; n];
        for (i, row) in self.rows.iter().enumerate() {
            for &(j, _, _, _) in &row.edges {
                if j <= i || j >= n {
                    return Err("optimizer needs a forward dependency graph".into());
                }
                preds[j] += 1;
            }
        }
        // Each pass uses a different priority, but all face the same two latency
        // scenarios. Never trade a predicted wait for a reuse hit.
        let mut best = (0..[1, 3, 6][self.effort as usize])
            .filter_map(|pass| self.schedule(&preds, pass))
            .min_by_key(Proposal::price);
        if let Some(p) = &mut best {
            let base = (0..n).map(|i| (i, u32::from(self.rows[i].stall)));
            (p.base_cycles, p.base_miss_cycles) = self.replay(base);
        }
        Ok(best)
    }

    fn replay(&self, stream: impl Iterator<Item = (usize, u32)>) -> (u64, u64) {
        let mut back = vec![(0, 0); self.rows.len()];
        let (mut hit, mut miss) = (0u64, 0u64);
        for (i, stall) in stream {
            hit = hit.max(back[i].0);
            miss = miss.max(back[i].1);
            for &(j, _, fast, slow) in &self.rows[i].edges {
                back[j].0 = back[j].0.max(hit + u64::from(fast));
                back[j].1 = back[j].1.max(miss + u64::from(slow));
            }
            hit += u64::from(stall);
            miss += u64::from(stall);
        }
        (hit, miss)
    }

    fn schedule(&self, preds: &[usize], pass: usize) -> Option<Proposal> {
        let rows = &self.rows;
        let n = rows.len();
        let mut left = preds.to_vec();
        let mut height = vec![0u64; n];
        // Passes differ only in reuse weight, miss model and load priority.
        let (bias, miss, expedite) = [
            (1u64, false, false),
            (6, false, false),
            (2, true, false),
            (15, false, false),
            (0, false, true),
            (4, true, false),
        ][pass];
        let delay = |wait: u32, slow: u32| u64::from(if miss { slow } else { wait });
        for (i, row) in rows.iter().enumerate().rev() {
            height[i] = u64::from(row.latency.max(row.sink));
            if row.asynchronous {
                // Prioritize address calculations even when the launch itself
                // isn't ready yet or doesn't have a local result.
                height[i] += 64;
            }
            for &(j, gap, wait, slow) in &row.edges {
                let cost = (gap as u64).max(delay(wait, slow)).max(2);
                height[i] = height[i].max(height[j] + cost);
            }
        }
        // Separate issue time (what fits in a 4-bit stall) from elapsed time
        // (a scoreboard can block for hundreds of cycles). Every edge fires once.
        let mut ready = BinaryHeap::new();
        let mut future = BinaryHeap::new();
        let mut earliest = vec![0u64; n];
        let mut back = vec![0u64; n];
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut stalls = Vec::with_capacity(n);
        let mut issue = 0;
        let mut elapsed = 0;
        let mut finish = 0;
        let mut open = self.deferred;
        let mut overlap = 0;
        let mut launch_cost = 0;
        let mut reuse = 0;
        for (i, &count) in preds.iter().enumerate() {
            if count == 0 {
                future.push(Reverse((0u64, i)));
            }
        }
        let mut window = Vec::with_capacity(24);
        while order.len() < n {
            let now = if ready.is_empty() {
                elapsed.max(future.peek()?.0 .0)
            } else {
                elapsed
            };
            while future.peek().is_some_and(|x| x.0 .0 <= now) {
                let Reverse((_, i)) = future.pop()?;
                ready.push((height[i], Reverse(i)));
            }
            window.clear();
            let limit = [6, 12, 24][self.effort as usize];
            window.extend(std::iter::from_fn(|| ready.pop()).take(limit));
            let score = |&(h, Reverse(i)): &(u64, Reverse<usize>)| {
                let adj = order.last().map_or(0, |&j| hits(&rows[j], &rows[i]));
                let bonus = if rows[i].asynchronous || (expedite && rows[i].launch) {
                    64
                } else {
                    0
                };
                (
                    open && rows[i].passes,
                    h + bonus + bias * u64::from(adj),
                    adj,
                    Reverse(i),
                )
            };
            let best = window.iter().copied().max_by_key(score)?;
            let i = best.1 .0;
            ready.extend(window.iter().copied().filter(|x| *x != best));
            let mut at = issue.max(earliest[i]);
            if let Some(&prev) = order.last() {
                reuse += hits(&rows[prev], &rows[i]);
                let before = issue - 2;
                if i == prev + 1 && rows[prev].edges.iter().any(|&(j, g, _, _)| j == i && g > 1) {
                    at = at.max(before + u64::from(rows[prev].stall));
                }
                if at - before > 15 {
                    return None;
                }
                stalls.push((at - before) as u32);
            }
            open &= rows[i].passes;
            overlap += u32::from(open);
            order.push(i);
            elapsed = (elapsed + at - issue).max(back[i]);
            if rows[i].asynchronous {
                launch_cost += elapsed;
            }
            finish = finish.max(at + u64::from(rows[i].sink));
            issue = at + 2;
            for &(j, gap, wait, slow) in &rows[i].edges {
                earliest[j] = earliest[j].max(at + u64::from(gap));
                back[j] = back[j].max(elapsed + delay(wait, slow));
                left[j] -= 1;
                if left[j] == 0 {
                    let when = back[j].max(elapsed + 2 + earliest[j].saturating_sub(issue));
                    future.push(Reverse((when, j)));
                }
            }
            elapsed += 2;
        }
        let last = *order.last()?;
        let tail = finish
            .saturating_sub(issue - 2)
            .max(2)
            .max(rows[last].stall as u64);
        if tail > 15 {
            return None;
        }
        stalls.push(tail as u32);
        let (cycles, miss_cycles) = self.replay(order.iter().copied().zip(stalls.iter().copied()));
        Some(Proposal {
            base_cycles: 0,
            base_miss_cycles: 0,
            cycles,
            miss_cycles,
            order,
            stalls,
            launch_cost,
            hits: reuse,
            overlap,
        })
    }
}

/// Legal slot masks for the final words. The editor intersects these with
/// its own liveness check through the next measured cache flush.
pub fn reuse_masks(
    schema: &sass_schema_bin::CompiledSchema,
    words: &[u128],
    synthesis: ReuseSynthesis,
) -> Result<Vec<u8>, String> {
    let insts =
        sass_schema_bin::decode_stream(schema, words, None, true).map_err(|e| e.to_string())?;
    let mut ctrl: Vec<_> = insts.iter().map(|inst| inst.ctrl).collect();
    let cfg = sass_cfg::build_cfg(&insts, None);
    crate::yield_reuse::synthesize_and_prune_reuse(
        schema,
        &cfg,
        &insts,
        words,
        &mut ctrl,
        &Default::default(),
        synthesis,
    );
    Ok(ctrl.into_iter().map(|c| c.reuse_mask).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row() -> Row {
        Row {
            stall: 2,
            ports: [-1; 4],
            ..Default::default()
        }
    }

    #[test]
    fn variable_waits_and_fixed_stalls_are_separate() {
        let mut rows = vec![row(); 5];
        rows[0].edges.push((1, 1, 80, 400));
        rows[2].edges.push((3, 4, 0, 0));
        let p = Run {
            rows,
            effort: 2,
            deferred: false,
        }
        .search()
        .unwrap()
        .unwrap();
        assert_eq!(p.order, [0, 2, 4, 3, 1]);
        assert_eq!(p.stalls, [2; 5]);
        assert_eq!((p.cycles, p.miss_cycles), (82, 402));
        assert_eq!((p.base_cycles, p.base_miss_cycles), (88, 408));
    }

    #[test]
    fn group_same_port_reads_and_defer_the_trigger() {
        let mut rows = vec![row(); 4];
        rows[1].ports[0] = 12;
        rows[3].ports[0] = 12;
        rows[1].passes = true;
        rows[3].passes = true;
        let p = Run {
            rows,
            effort: 1,
            deferred: true,
        }
        .search()
        .unwrap()
        .unwrap();
        assert_eq!(p.order[..2], [1, 3]);
        assert_eq!((p.hits, p.overlap), (1, 2));
    }

    #[test]
    fn no_backward_edges_or_unencodable_gaps() {
        let mut r = Run {
            rows: vec![row(); 2],
            effort: 0,
            deferred: false,
        };
        r.rows[0].edges.push((1, 16, 0, 0));
        assert!(r.search().unwrap().is_none());
        r.rows[1].edges.push((0, 1, 0, 0));
        assert!(r.search().is_err());
    }

    #[test]
    fn wide_ready_set_stays_bounded() {
        let rows = vec![row(); 20_000];
        let p = Run {
            rows,
            effort: 2,
            deferred: false,
        }
        .search()
        .unwrap()
        .unwrap();
        assert_eq!(p.cycles, 40_000);
    }
}
