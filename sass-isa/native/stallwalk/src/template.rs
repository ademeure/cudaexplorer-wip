use crate::ffi::slice_in;
use crate::input::*;
use crate::*;

pub(crate) fn template_csr(off: &[i64], data: &[i64], map: &[i64], nt: usize) -> Res<(Vec<i64>,Vec<i64>)> {
    if off.len()!=nt+1 || !csr_ok(off,data.len()) { return refuse("template CSR"); }
    let mut o=vec![0];let mut d=Vec::new();
    for &t in map { d.extend_from_slice(csr(off,data,t as usize));o.push(d.len() as i64); }
    Ok((o,d))
}
pub(crate) fn template_ids(off:&[i64], data:&[i64]) -> Res<Vec<i64>> {
    let mut ids=Vec::with_capacity(data.len());
    for i in 0..off.len()-1 { for &r in csr(off,data,i) {
        if r<0 || r>u32::MAX as i64 || i>i32::MAX as usize { return refuse("template row/register ID"); }
        ids.push(((i as i64)<<32)|r);
    }}Ok(ids)
}
pub(crate) fn template_edges(src:&[i64],dst:&[i64],flt:&[i64],n:usize) -> Res<(Vec<i64>,Vec<i64>,Vec<i64>)> {
    if src.len()!=dst.len() || src.len()!=flt.len() {return refuse("template edges");}
    let mut lists=vec![Vec::new();n];
    for j in 0..src.len() {
        if src[j]<0 || src[j] as usize>=n || dst[j]<0 || dst[j] as usize>=n {return refuse("template edge row");}
        lists[src[j] as usize].push((dst[j],flt[j]));
    }
    let mut off=vec![0];let mut rows=Vec::new();let mut filters=Vec::new();
    for list in lists {for (d,f) in list {rows.push(d);filters.push(f);}off.push(rows.len() as i64);}
    Ok((off,rows,filters))
}
pub(crate) fn template_expand(raw:&[i64]) -> Res<Option<Vec<i64>>> {
    let input=Input::parse(raw)?;let sec=&input.sec;let sc=sec[S_SCALARS];
    let nt=match sc.get(14) {Some(&x) if x>0=>x as usize,_=>return Ok(None)};
    if sc.len()!=15 || sc[10]==0 || sc[0]<0 || sc[1]<0 {return refuse("template mode");}
    let n=sc[0] as usize;let nr=sc[1] as usize;let map=sec[S_HB];
    if map.len()!=n || map.iter().any(|&x|x<0 || x as usize>=nt) {return refuse("template occurrence map");}
    let mut out:Vec<Vec<i64>>=sec.iter().map(|s|s.to_vec()).collect();out[S_SCALARS].truncate(14);
    for f in [S_WRTDB,S_READB,S_WATDB,S_FLAGS,S_GUARD,S_GPRED,S_EGRD,S_CQ,S_CQS,S_CRQ,S_CRQS,S_CRQR,S_CRQG,S_CWR,S_XRD,S_IFK,S_SBPID] {
        if sec[f].len()!=nt {return refuse("template scalar column");}
        out[f]=map.iter().map(|&t|sec[f][t as usize]).collect();
    }
    for (off,data) in [(S_READS_OFF,S_READS),(S_WRITES_OFF,S_WRITES),(S_WREADS_OFF,S_WREADS),(S_PW_OFF,S_PW)] {
        let (a,b)=template_csr(sec[off],sec[data],map,nt)?;out[off]=a;out[data]=b;
    }
    let rids=template_ids(&out[S_READS_OFF],&out[S_READS])?;
    out[S_R_RAWCID]=rids.clone();out[S_R_SBCID]=rids;
    let wids=template_ids(&out[S_WRITES_OFF],&out[S_WRITES])?;
    for f in [S_W_RAWPID,S_W_WAWPID,S_W_WAWCID,S_W_WARCID,S_W_EWARCID,S_W_SBPID,S_W_SBWPID] {out[f]=wids.clone();}
    for f in [S_W_HBPID,S_W_HBR_PID,S_W_HBW_PID] {out[f]=vec![-1;out[S_WRITES].len()];}
    let wrids=template_ids(&out[S_WREADS_OFF],&out[S_WREADS])?;
    out[S_WR_WARPID]=wrids.clone();out[S_WR_EWARPID]=wrids;
    out[S_FSIG_ID]=(0..n as i64).collect();
    let nk=sec[S_IF_MAX].len();
    if sec[S_IF_FLOOR].len()!=nk*nt {return refuse("template issue floors");}
    out[S_IF_FLOOR]=(0..nk).flat_map(|k|map.iter().map(move|&t|sec[S_IF_FLOOR][k*nt+t as usize])).collect();
    for (o,d,f) in [(S_FWD_OFF,S_FWD,S_FWD_FLT),(S_BACK_OFF,S_BACK,S_BACK_FLT)] {
        let(a,b,c)=template_edges(sec[o],sec[d],sec[f],n)?;out[o]=a;out[d]=b;out[f]=c;
    }
    // Every global foreign consumer is retained; row forms refine semantic grouping.
    let mut rd=vec![Vec::new();nr];let mut wr=vec![Vec::new();nr];
    for i in 0..n {for (off,data,tab) in [(S_READS_OFF,S_READS,&mut rd),(S_WRITES_OFF,S_WRITES,&mut wr)] {
        for (q,&r) in csr(&out[off],&out[data],i).iter().enumerate() {
            if r<0 || r as usize>=nr {return refuse("template register");}
            tab[r as usize].push((i,q));
        }
    }}
    let mut idx=Vec::new();let mut cid=Vec::new();let mut cid2=Vec::new();let mut cq=Vec::new();let mut roff=vec![0];let mut rows=Vec::new();
    let empty:Vec<(usize,usize)>=Vec::new();
    for kind in 0..4 {for r in 0..nr {
        idx.push(cid.len() as i64);
        for &(i,q) in if sec[S_JOPQ].is_empty() {&empty} else if kind==0 {&rd[r]} else {&wr[r]} {
            let id=((i as i64)<<32)|r as i64;
            cid.push(id);cid2.push(if kind==0 {id}else{-1});cq.push(if kind>=2 {out[S_CQ][i]}else{-1});
            rows.extend_from_slice(&[i as i64,q as i64]);roff.push(rows.len() as i64);
        }
    }}idx.push(cid.len() as i64);
    out[S_OF_IDX]=idx;out[S_OF_CID]=cid;out[S_OF_CID2]=cid2;out[S_OF_CQ]=cq;out[S_OF_ROWS_OFF]=roff;out[S_OF_ROWS]=rows;
    out[S_HB_OFF]=vec![0;nr+1];out[S_HB]=vec![];
    let mut result=vec![MAGIC,N_SECTIONS as i64];let mut body=Vec::new();let head=2+2*N_SECTIONS;
    for values in &out {result.push((head+body.len()) as i64);result.push(values.len() as i64);body.extend_from_slice(values);}
    result.extend(body);Ok(Some(result))
}
#[no_mangle]
pub unsafe extern "C" fn stallwalk_template_expand(inp:*const i64,n:usize,out:*mut *mut i64,out_n:*mut usize)->i32 {
    let result=std::panic::catch_unwind(||template_expand(slice_in(inp,n)));
    match result {Ok(Ok(Some(v)))=>{let mut b=v.into_boxed_slice();*out=b.as_mut_ptr();*out_n=b.len();std::mem::forget(b);0},_=>-1}
}
