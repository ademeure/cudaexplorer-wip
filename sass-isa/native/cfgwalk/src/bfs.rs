use std::collections::VecDeque;
use crate::input::*;
use crate::sim::*;
use crate::state::*;
use crate::*;

pub(crate) fn unmet(c: &Ctx, regs: &Regs, ev: &Ev, at: usize) -> bool {
    if !(c.unk_closed && ev.kind == W) {
        return false;
    }
    let rg = regs.get(ev.regs);
    if c.hidden_ur && rg.iter().any(|&x| c.reg_f(x, GF_UR_PREFIX)) {
        return false;
    }
    let sc = c.row_scope[at];
    if c.uexit && rg.iter().any(|&x| c.reg_f(x, GF_UNIFORM_DEST)) {
        let reach = if sc < 0 { c.exits_any } else { c.scope_exits[sc as usize] != 0 };
        if reach {
            return false;
        }
    }
    let pos = ev.pos as i64;
    if sc < 0 {
        return rg.iter().all(|&x| c.reg_readers[x as usize] == 0 && c.writers.get(x as usize).iter().all(|&k| k == pos));
    }
    let (rows, reads) = (&c.scope_rows[sc as usize], &c.scope_reads[sc as usize]);
    rg.iter()
        .all(|&x| !reads.contains(&(x as i64)) && c.writers.get(x as usize).iter().all(|&k| !rows.contains(&k) || k == pos))
}

pub fn run(raw: &[i64], names: &[u8]) -> Result<Vec<Rec>, Refusal> {
    let inp = Input::parse(raw, names)?;
    let c = Ctx::new(&inp)?;
    let n_blocks = c.starts.len();
    let mut regs = Regs::new();
    let mut out = Out { recs: Vec::new(), seen: HashMap::default(), info: c.info };
    let mut states: Interner<State> = Interner::new();
    let mut rets: Interner<Vec<i64>> = Interner::new();
    let empty = states.intern(empty_state());
    let ret0 = rets.intern(Vec::new());
    let mut visited: HashSet<(u32, u32, u32)> = HashSet::default();
    let mut work: VecDeque<(u32, u32, u32)> = VecDeque::new();
    let mut nexact: HashMap<(u32, u32), i64> = HashMap::default();
    let mut joined: HashMap<(u32, u32), u32> = HashMap::default();
    let mut jacc: HashMap<(u32, u32), JoinAcc> = HashMap::default();
    for &rb in c.entries {
        let k0 = (rb as u32, empty, ret0);
        if visited.insert(k0) {
            work.push_back(k0);
            *nexact.entry((rb as u32, ret0)).or_insert(0) += 1;
        }
    }
    // Python's ints do not wrap: a product past i64 saturates (never reached)
    let cap = c.max_visits.max((n_blocks as i64).saturating_mul(c.join_after.saturating_add(16)));
    let mut visits: i64 = 0;
    let mut truncated = false;
    let mut sim = Sim {
        c: &c,
        regs: &mut regs,
        out: &mut out,
        ar: Vec::new(),
        pend: Default::default(),
        rd: vec![false; c.reg_flags.len()],
        wr: vec![false; c.reg_flags.len()],
        buf: Vec::new(),
        marked: HashMap::default(),
        live: [vec![Vec::new(); c.reg_flags.len()], vec![Vec::new(); c.reg_flags.len()]],
        live_regs: Vec::new(),
        holds: Default::default(),
        young: Vec::new(),
    };
    let prof = std::env::var_os("CFGWALK_PROF").is_some();
    let mut tm = [0f64; 6];
    let mut tick = std::time::Instant::now();
    let mut lap = |k: usize, tm: &mut [f64; 6]| {
        if prof {
            let now = std::time::Instant::now();
            tm[k] += (now - tick).as_secs_f64();
            tick = now;
        }
    };
    while let Some(&front) = work.front() {
        if visits >= cap {
            truncated = true;
            break;
        }
        visits += 1;
        work.pop_front();
        let (b, sid, rid) = front;
        let b = b as usize;
        let mut ar = std::mem::take(&mut sim.ar);
        let mut pend = std::mem::take(&mut sim.pend);
        let nseq = thaw(states.get(sid), &mut ar, &mut pend);
        sim.ar = ar;
        sim.pend = pend;
        lap(0, &mut tm);
        let ever0 = states.get(sid).ever;
        let (ever, _nseq) = sim.block(ever0, nseq, c.starts[b] as usize, c.ends[b] as usize)?;
        lap(1, &mut tm);
        let row = c.ends[b] as usize - 1;
        let term_root = c.row_root[row] as u32;
        let ret: Vec<i64> = rets.get(rid).clone();
        let ret_last = ret.last().copied();
        let is_ret = c.rf(row, RF_RET);
        let lost = is_ret && ret_last == Some(RET_LOST);
        let ar = &sim.ar;
        let pend = &sim.pend;
        let any_regs = |lists: std::ops::Range<usize>| lists.into_iter().any(|x| pend[x].iter().any(|&e| ar[e].regs != 0));
        let follow = c.rf(row, RF_JT) && pend[6].iter().all(|&e| ar[e].kind != W || unmet(&c, sim.regs, &ar[e], row));
        let dropx = (c.rf(row, RF_UNK_ROWS) && !follow)
            || (is_ret
                && ((ret.is_empty() && c.rf(row, RF_UNK_RETS))
                    || c.rf(row, RF_UNK_UNPROVEN)
                    || ret_last == Some(RET_NONE)));
        let any_pend = (0..7).any(|x| !pend[x].is_empty());
        let term = c.root_name(term_root).to_string();
        if lost && any_regs(0..7) {
            sim.out.emit("X3", "call-depth", row as i64, -1, -1, -1, 0, true, term.clone());
        } else if dropx
            && (0..7).any(|x| {
                pend[x].iter().any(|&e| {
                    ar[e].regs != 0
                        && !((c.rf(row, RF_BRXJMX) || c.rf(row, RF_UNK_BSYNC)) && unmet(&c, sim.regs, &ar[e], row))
                })
            })
        {
            sim.out.emit("X3", "transfer-unresolved", row as i64, -1, -1, -1, 0, true, term.clone());
        } else if any_pend
            && (dropx || (is_ret && (ret.is_empty() || lost)) || (c.rf(row, RF_BREAK) && c.edges.get(b).is_empty()))
        {
            sim.out.emit("X3", "cfg-unresolved", row as i64, -1, -1, -1, 0, false, term.clone());
        }
        let eg = c.edges.get(b);
        let mut out_edges: Vec<(i64, i64, u32)> = eg.chunks(2).map(|p| (p[0], p[1], rid)).collect();
        if c.rf(row, RF_JT) {
            for e in out_edges.iter_mut() {
                if e.1 == c.cls_brft {
                    e.1 = c.cls_jt;
                }
            }
            if follow {
                for &t in c.jt.get(row) {
                    out_edges.push((c.block_of[t as usize], c.cls_jt, rid));
                }
            }
        }
        if is_ret && !lost {
            if let Some(target) = ret_last.filter(|&t| t != RET_NONE) {
                let tail = rets.intern(ret[..ret.len() - 1].to_vec());
                out_edges.push((target, c.cls_br, tail));
            }
        }
        if c.rf(row, RF_CALL) {
            let ct = c.row_callt[row];
            if ct >= 0 && c.rf(row, RF_CALL_NORET) {
                // code no RET is reached from: no return point to pop, so none is pushed
                out_edges.push((c.block_of[ct as usize], c.cls_ft, rid));
            } else if ct >= 0 {
                let cont = eg.chunks(2).find(|p| p[1] == c.cls_call).map(|p| p[0]).unwrap_or(RET_NONE);
                let mut inner = ret.clone();
                inner.push(cont);
                if inner.len() as i64 > c.call_depth {
                    if any_regs(0..7) {
                        sim.out.emit("X3", "call-depth", row as i64, -1, -1, -1, 0, true, term.clone());
                    }
                    let mut v = vec![RET_LOST];
                    v.extend_from_slice(&inner[2.min(inner.len())..]);
                    inner = v;
                }
                let iid = rets.intern(inner);
                out_edges.push((c.block_of[ct as usize], c.cls_ft, iid));
            } else if any_regs(0..6)
                || pend[6].iter().any(|&e| {
                    ar[e].regs != 0 && (ar[e].kind == W || c.rf(row, RF_UNK_CALLS) || c.rf(row, RF_UNK_ABS_RETURNS))
                })
            {
                sim.out.emit("X3", "call-unresolved", row as i64, -1, -1, -1, 0, true, term.clone());
            } else if any_pend {
                sim.out.emit("X3", "cfg-unresolved", row as i64, -1, -1, -1, 0, false, term.clone());
            }
        }
        lap(2, &mut tm);
        let mut frozen: HashMap<i64, u32> = HashMap::default();
        for (v, cls, r2) in out_edges {
            // the silicon bound past this block's branch row stall
            let extra = c.class_charge[b * c.n_classes + cls as usize];
            let st2 = match frozen.get(&extra) {
                Some(&s) => s,
                None => {
                    let s = states.intern(freeze(&sim.ar, &sim.pend, ever, extra, c.age_cap));
                    frozen.insert(extra, s);
                    s
                }
            };
            lap(3, &mut tm);
            let key = (v as u32, r2);
            let ne = *nexact.get(&key).unwrap_or(&0);
            let (k2, exact) = if ne >= c.join_after {
                let j0 = joined.get(&key).copied();
                let acc = jacc.entry(key).or_insert_with(JoinAcc::new);
                let changed = acc.add(st2, states.get(st2));
                if !changed && j0.is_some() {
                    continue;
                }
                let j1 = match acc.out {
                    Some(s) => s,
                    None => {
                        let s = states.intern(acc.state());
                        acc.out = Some(s);
                        s
                    }
                };
                joined.insert(key, j1);
                ((v as u32, j1, r2), false)
            } else {
                ((v as u32, st2, r2), true)
            };
            lap(4, &mut tm);
            if visited.insert(k2) {
                work.push_back(k2);
                if exact {
                    *nexact.entry(key).or_insert(0) += 1;
                }
            }
            lap(5, &mut tm);
        }
    }
    if prof {
        eprintln!("cfgwalk prof: thaw {:.3} sim {:.3} x3+edges {:.3} freeze {:.3} join {:.3} visited {:.3}; visits {} states {}",
                  tm[0], tm[1], tm[2], tm[3], tm[4], tm[5], visits, states.tab.len());
    }
    if truncated {
        sim.out.emit("X3", "cfg-truncated", -1, -1, -1, -1, 0, true, format!("visits={cap}"));
    }
    drop(sim);
    Ok(out.recs)
}
