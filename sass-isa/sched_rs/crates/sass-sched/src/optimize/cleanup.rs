//! Proofs for edits which change the number of instructions. A proof is local
//! to one program, before any motion or renaming. Unrecognised facts cost a win.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Deserialize, Default, Clone)]
#[serde(default)]
pub struct Fact {
    reads: Vec<u16>,
    writes: Vec<u16>,
    // Only unguarded, total, register-only functions with no implicit state.
    pure: bool,
    // A scalar operation with exactly identified uniform sources.
    scalar: bool,
    pinned: bool,
    target: Option<usize>,
    stops: bool,
    // Original text of a TRYWAIT, and predicate number of its negative BRA.
    poll: Option<(String, u8)>,
    retry: Option<u8>,
    jump: bool,
    yield_op: bool,
    // (destination, source UR or literal). A source UR occupies -1..=-80.
    uniform: Option<(usize, i64)>,
    // Forget the register file on any operation with unmodelled writes.
    opaque: bool,
}

#[derive(Serialize, Debug, PartialEq)]
pub struct Fold {
    poll: usize,
    branch: usize,
    cold: Option<(usize, usize)>,
    // end-exclusive index of the success-path prefix to execute before the retry.
    through: usize,
}

#[derive(Serialize, Debug)]
pub struct Cleanup {
    uniform: Vec<usize>,
    folds: Vec<Fold>,
    // (use position, old UR, replacement UR, with None denoting URZ)
    renames: Vec<(usize, usize, Option<usize>)>,
}

type Values = [Option<i64>; 80];

// Uniform registers are numbered from here (reschedule.UR_BASE).
const UNIFORM: u16 = 512;

fn forget(state: &mut Values, r: usize) {
    if r < state.len() {
        state[r] = None;
        for v in state {
            if *v == Some(-1 - r as i64) {
                *v = None;
            }
        }
    }
}

// A uniform register is one per warp. Once a branch may have split the warp, the
// other lanes can write one before these lanes resume, whatever the branches say
// about who reaches whom. So facts hold only in straight-line code: forget them
// at every branch and every branch target. An unknown value copied from URn is
// equivalent to URn only until the next write of URn.
fn redundancies(rows: &[Fact], incoming: &[usize]) -> Vec<usize> {
    let mut state: Values = [None; 80];
    let mut remove = vec![];
    for (i, row) in rows.iter().enumerate() {
        if row.opaque || incoming[i] > 0 {
            state.fill(None);
        }
        if let Some((d, src)) = row.uniform {
            if d >= 80 || src < -80 {
                return vec![];
            }
            let val = if src < 0 {
                state[(-1 - src) as usize].unwrap_or(src)
            } else {
                src
            };
            let same = state[d] == Some(val) || val == -1 - d as i64 || src == -1 - d as i64;
            if same && incoming[i] == 0 && !row.pinned {
                remove.push(i);
            }
            if !same {
                forget(&mut state, d);
                state[d] = Some(val);
            }
        } else {
            for &reg in &row.writes {
                if reg >= UNIFORM {
                    forget(&mut state, usize::from(reg - UNIFORM));
                }
            }
        }
        if row.target.is_some() || row.stops {
            state.fill(None);
        }
    }
    remove
}

#[derive(Default)]
struct Repeat {
    inputs: BTreeSet<u16>,
    defined: BTreeSet<u16>,
}

impl Repeat {
    // No write to a value read before its first definition, including within
    // the same instruction. On replay all external inputs are therefore
    // identical, and induction over the sequence proves every result equal.
    // That holds for each lane's own registers only. A poll can pass for some
    // lanes of a warp and fail for others, and the lanes that passed may write
    // a uniform register this row reads, or read one it would write again.
    fn append(&mut self, r: &Fact) -> bool {
        let uniform = r.reads.iter().chain(&r.writes).any(|&x| x >= UNIFORM);
        if r.pinned || !r.pure || uniform {
            return false;
        }
        self.inputs
            .extend(r.reads.iter().filter(|x| !self.defined.contains(x)));
        if r.writes.iter().any(|x| self.inputs.contains(x)) {
            return false;
        }
        self.defined.extend(&r.writes);
        true
    }
}

pub fn analyze(rows: &[Fact]) -> Result<Cleanup, String> {
    let mut incoming = vec![0; rows.len()];
    for r in rows {
        if let Some(t) = r.target {
            *incoming.get_mut(t).ok_or("branch leaves listing")? += 1;
        }
    }
    let mut folds = vec![];
    for (i, r) in rows.iter().enumerate() {
        let Some((_, pred)) = &r.poll else { continue };
        if r.pinned || incoming[i] > 1 {
            continue;
        }
        let mut repeat = Repeat::default();
        repeat.inputs.extend(&r.reads);
        let mut b = i + 1;
        while b < rows.len() && incoming[b] == 0 && repeat.append(&rows[b]) {
            b += 1;
        }
        let Some(branch) = rows.get(b) else { continue };
        if branch.pinned || incoming[b] > 0 || branch.retry != Some(*pred) {
            continue;
        }
        let Some(cold) = branch.target else { continue };
        let block = if cold == i {
            // An existing direct retry can still hide the success-path prefix.
            None
        } else {
            if incoming[i] != 0 {
                continue;
            }
            if cold <= b + 1 || !rows[cold - 1].stops || incoming[cold] != 2 {
                continue;
            }
            let wait = cold + usize::from(rows[cold].yield_op);
            let end = wait + 2;
            if end >= rows.len()
                || rows[wait].poll != r.poll
                || rows[wait + 1].retry != Some(*pred)
                || rows[wait + 1].target != Some(cold)
                || !rows[end].jump
                || rows[end].target != Some(b + 1)
                || rows[cold..=end].iter().any(|r| r.pinned)
                || incoming[cold + 1..=end].iter().any(|&x| x != 0)
            {
                continue;
            }
            Some((cold, end))
        };
        // Only the retry's success branch may also enter the fallthrough.
        let mut through = b + 1;
        while through < block.map_or(rows.len(), |(start, _)| start)
            && incoming[through] == usize::from(block.is_some() && through == b + 1)
            && repeat.append(&rows[through])
        {
            through += 1;
        }
        if through == rows.len() || (through == b + 1 && block.is_none()) {
            continue;
        }
        folds.push(Fold {
            poll: i,
            branch: b,
            cold: block,
            through,
        });
    }
    // Don't change dataflow and the replay proof in the same window.
    let mut protected = vec![false; rows.len()];
    for f in &folds {
        protected[f.poll..f.through].fill(true);
        if let Some((start, end)) = f.cold {
            protected[start..=end].fill(true);
        }
    }
    let mut uniform = redundancies(rows, &incoming);
    uniform.retain(|&i| !protected[i]);
    for &i in &uniform {
        protected[i] = true;
    }
    let mut renames = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        let Some((dst, src)) = r.uniform else {
            continue;
        };
        if !r.scalar
            || r.pinned
            || protected[i]
            || incoming[i] > 0
            || dst >= 80
            || !(-80..=0).contains(&src)
        {
            continue;
        }
        // Forward a short-lived copy or zero until a full, unguarded
        // overwrite. Never extend the source's live range: it must already
        // have a later user. Disjoint windows let all proofs compose.
        let source = (src < 0).then_some((-1 - src) as usize);
        let dest = UNIFORM + dst as u16;
        let mut reads = vec![];
        let mut live = source.is_none();
        for j in i + 1..rows.len().min(i + 33) {
            let row = &rows[j];
            if protected[j] || incoming[j] > 0 || !row.scalar || row.pinned {
                break;
            }
            if row.writes.contains(&dest) {
                if row.uniform.is_some_and(|(d, _)| d == dst)
                    && !row.reads.contains(&dest)
                    && live
                    && !reads.is_empty()
                {
                    uniform.push(i);
                    renames.extend(reads.into_iter().map(|k| (k, dst, source)));
                    protected[i..=j].fill(true);
                }
                break;
            }
            if let Some(reg) = source {
                let reg = UNIFORM + reg as u16;
                if row.writes.contains(&reg) {
                    break;
                }
                live |= row.reads.contains(&reg);
            }
            if row.reads.contains(&dest) {
                reads.push(j);
                live = source.is_none();
            }
        }
    }
    uniform.sort_unstable();
    Ok(Cleanup {
        uniform,
        folds,
        renames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_facts_end_at_every_branch_and_branch_target() {
        let mut f = vec![Fact::default(); 5];
        f[0].uniform = Some((5, 7));
        f[2].uniform = Some((5, 7));
        assert_eq!(analyze(&f).unwrap().uniform, [2]);
        f[1].target = Some(4); // a branch between the two may split the warp
        assert!(analyze(&f).unwrap().uniform.is_empty());
        f[1].target = None;
        f[3].target = Some(1); // other lanes may enter between the two
        assert!(analyze(&f).unwrap().uniform.is_empty());
    }

    #[test]
    fn copy_source_is_killed_even_by_a_possible_write() {
        let mut f = vec![Fact::default(); 3];
        f[0].uniform = Some((4, -7));
        f[2].uniform = Some((4, -7));
        assert_eq!(analyze(&f).unwrap().uniform, [2]);
        f[1].writes.push(518);
        assert!(analyze(&f).unwrap().uniform.is_empty());
    }

    #[test]
    fn coalescing_does_not_extend_a_source_lifetime() {
        let mut f = vec![
            Fact {
                scalar: true,
                ..Fact::default()
            };
            4
        ];
        f[0].uniform = Some((4, -7));
        f[1].reads.push(516);
        f[3].writes.push(516);
        f[3].uniform = Some((4, 9));
        assert!(analyze(&f).unwrap().renames.is_empty());
        f[2].reads.push(518);
        let proof = analyze(&f).unwrap();
        assert_eq!(proof.uniform, [0]);
        assert_eq!(proof.renames, [(1, 4, Some(6))]);
        f[1].writes.push(518);
        assert!(analyze(&f).unwrap().renames.is_empty());
    }

    #[test]
    fn retry_proof_includes_inputs_and_ownership() {
        let mut f = vec![Fact::default(); 9];
        f[0].poll = Some(("poll".into(), 2));
        f[0].reads.push(4);
        f[1].pure = true;
        f[1].reads.push(3);
        f[1].writes.push(5);
        f[2].retry = Some(2);
        f[2].target = Some(5);
        f[3].pure = true;
        f[3].reads.push(5);
        f[3].writes.push(6);
        f[4].stops = true;
        f[5].yield_op = true;
        f[6] = f[0].clone();
        f[7] = f[2].clone();
        f[8].jump = true;
        f[8].target = Some(3);
        assert_eq!(
            analyze(&f).unwrap().folds,
            [Fold {
                poll: 0,
                branch: 2,
                cold: Some((5, 8)),
                through: 4,
            }]
        );
        f[1].writes = vec![4];
        assert!(analyze(&f).unwrap().folds.is_empty());
        f[1].writes = vec![3];
        assert!(analyze(&f).unwrap().folds.is_empty());
        f[1].writes = vec![5];
        for reads in [vec![3, UNIFORM + 4], vec![UNIFORM + 4]] {
            f[1].reads = reads; // a uniform register, which lanes that passed may write
            assert!(analyze(&f).unwrap().folds.is_empty());
        }
        f[1].reads = vec![3];
        f[4].target = Some(6);
        assert!(analyze(&f).unwrap().folds.is_empty());
        f[4].target = None;
        f[4].stops = false;
        assert!(analyze(&f).unwrap().folds.is_empty());
    }
}
