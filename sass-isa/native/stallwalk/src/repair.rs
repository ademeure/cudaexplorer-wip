use std::rc::Rc;
use std::sync::atomic::Ordering;
use crate::input::*;
use crate::join::*;
use crate::state::*;
use crate::walk::Cand;
use crate::*;

pub(crate) struct RoundOut {
    pub(crate) viol: Option<Viol>,
    pub(crate) pass: i64,
    pub(crate) row: i64,
    pub(crate) walked: bool,
}

impl Repair {
    pub(crate) fn round(&mut self, preds: &[i64], rlo: i64, skipped_last: bool) -> Res<RoundOut> {
        if skipped_last {
            match self.last {
                Some(v) => {
                    self.skipped.insert((v.p, v.c, v.route));
                }
                None => return refuse("shape: a skip with no violation"),
            }
        }
        if rlo >= 0 {
            // _ckpts_upto: a checkpoint at row k read stalls[..k] only
            self.ckpts.retain(|c| (c.row as i64) <= rlo);
            self.kept = None;
        }
        if rlo >= 0 {
            let lo = rlo as usize;
            if lo + preds.len() != self.preds.len() {
                return refuse("shape: the stalls' tail does not fit");
            }
            self.preds[lo..].copy_from_slice(preds);
        } else if !preds.is_empty() {
            return refuse("shape: stalls sent with no lowest raised row");
        }
        let inp = Input::parse(&self.raw)?;
        let k = K::new(&inp)?;
        let sh = self.sh.take().expect("shared state");
        let preds_ref: &[i64] = &self.preds;
        let mut w = new_walk(&k, sh, true, preds_ref, Some(&self.skipped));
        let res = Self::walk_and_scan(&mut w, &mut self.ckpts, &mut self.kept, &mut self.cands, &self.skipped);
        let walked_rows = w.i as u64;
        self.sh = Some(w.sh);
        let out = res?;
        if out.walked {
            self.walks += 1;
            self.rows += walked_rows;
        }
        self.last = out.viol;
        Ok(out)
    }

    pub(crate) fn walk_and_scan(
        w: &mut Walk,
        ckpts: &mut Vec<PassState>,
        kept: &mut Option<Vec<(i64, SnapRef)>>,
        cands: &mut HashMap<u32, (Rc<Vec<Cand>>, usize)>,
        skipped: &HashSet<(i64, i64, u32)>,
    ) -> Res<RoundOut> {
        let mut walked = false;
        let mut pass = 0i64;
        if kept.is_none() {
            walked = true;
            let nregs = w.k.nregs;
            let mut back_in: Back = HashMap::default();
            let mut opq_last: Vec<(i64, SnapRef)> = Vec::new();
            // the last pass's input joins, its sources' snapshots and loop-head setters
            let mut last: Option<(Back, HashMap<i64, SnapRef>, HashMap<i64, Ctl>)> = None;
            for p in 0..w.k.passes {
                pass = p as i64;
                w.pass = pass;
                let rp = match last.take() {
                    Some((pin, psrc, pctl)) => dirty_regs(&pin, &back_in, &pctl, nregs)
                        .filter(|m| m.iter().filter(|x| **x).count() <= REG_PASS_MAX)
                        .map(|mask| RegPass { mask, psrc }),
                    None => None,
                };
                // STALLWALK_REGPASS_CHECK: walk a register-only pass in full first, and
                // refuse unless both give the same violation, joins, snapshots (their
                // sharing too), loop-head setters and fixed-point verdict
                let check = rp.is_some() && std::env::var_os("STALLWALK_REGPASS_CHECK").is_some();
                let full = if check {
                    let got = w.walk_pass(&back_in, None, None, None)?;
                    Some((got, w.viol.take(), std::mem::take(&mut w.bsrc_at), std::mem::take(&mut w.ctl_at)))
                } else {
                    None
                };
                let (back_out, opq_at) = if p == 0 {
                    let resume = ckpts.last().cloned();
                    w.walk_pass(&back_in, resume, Some(ckpts), None)?
                } else {
                    w.walk_pass(&back_in, None, None, rp.as_ref())?
                };
                if rp.is_some() {
                    REG_PASSES.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(((fb, fo), fv, fs, fc)) = full {
                    REG_CHECKS.fetch_add(1, Ordering::Relaxed);
                    let same = fv == w.viol
                        && (w.viol.is_some()
                            || (back_strict_eq(&fb, &back_out)
                                && srcs_strict_eq(&fo, &opq_at)
                                && srcs_strict_eq(&fs, &w.bsrc_at)
                                && fc == w.ctl_at
                                && sharing(&fb, &fo, &fs) == sharing(&back_out, &opq_at, &w.bsrc_at)));
                    if !same {
                        // not a refusal by design ("shape:" is one): shadow-strict raises on it
                        return refuse("regpass: a register-only pass differs from the full pass (STALLWALK_REGPASS_CHECK)");
                    }
                }
                if let Some(v) = w.viol {
                    return Ok(RoundOut { viol: Some(v), pass, row: w.i as i64, walked });
                }
                opq_last = opq_at;
                if back_out.is_empty() {
                    break;
                }
                let mut psrc: HashMap<i64, SnapRef> = std::mem::take(&mut w.bsrc_at).into_iter().collect();
                psrc.extend(opq_last.iter().cloned());
                let settled = back_equal(&back_out, &back_in, rp.as_ref().map(|x| &x.mask));
                if check && settled != back_equal(&back_out, &back_in, None) {
                    return refuse("regpass: a register-only pass's masked fixed point differs from the full one (STALLWALK_REGPASS_CHECK)");
                }
                last = Some((back_in, psrc, std::mem::take(&mut w.ctl_at)));
                if settled {
                    break;
                }
                back_in = back_out;
            }
            // A candidate list is a function of its source's snapshot, kept while
            // the walk still holds that snapshot (a resumed pass restores it).
            let live: HashSet<u32> = opq_last.iter().map(|(_, s)| s.id).collect();
            cands.retain(|id, _| live.contains(id));
            *kept = Some(opq_last);
        }
        let srcs = kept
            .as_ref()
            .ok_or_else(|| Refusal("missing kept opaque sources".into()))?
            .clone();
        for (o, snap) in srcs.iter() {
            let ent = match cands.get(&snap.id) {
                Some(e) => e.clone(),
                None => {
                    let c = Rc::new(w.opaque_cands(*o, snap, true)?);
                    cands.insert(snap.id, (c.clone(), 0));
                    (c, 0)
                }
            };
            let (list, mut pos) = ent;
            while pos < list.len() {
                let v = list[pos].v;
                if !skipped.contains(&(v.p, v.c, v.route)) {
                    break;
                }
                pos += 1;
            }
            cands.insert(snap.id, (list.clone(), pos));
            if pos < list.len() {
                return Ok(RoundOut { viol: Some(list[pos].v), pass, row: w.i as i64, walked });
            }
        }
        Ok(RoundOut { viol: None, pass, row: w.i as i64, walked })
    }
}

