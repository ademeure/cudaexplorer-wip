//! Ring buffer decoder (`sasstrace/decode.py:decode_buffer` ring loop parity).

use crate::abi::{
    DecodeError, PackedRecord, WarpMeta, ERR_BAD_ARGS, ERR_LANE_DISAGREE, ERR_NOT_CONTIGUOUS,
    ERR_OFFSET_RANGE, ERR_OK, ERR_RING0_ALIGN, ERR_RING_OFFSET, ERR_RING_PAST_END, ERR_SHORT_BUF,
    ERR_SLOT_MAP, ERR_STATUS_IDX, PROFILE_VECTOR, STATUS_NOTE_BAD_TAG, STATUS_NOTE_NONE,
    STATUS_NOTE_NO_STATUS,
};

const STATUS_MAGIC: u32 = 0x5052_4157;
const LANES: usize = 32;
const SLOT_BYTES_VECTOR: usize = 512;
const META_OFF_USTGR: usize = 0xa0;
const SLOT_BYTES_USTGR_MIN: usize = META_OFF_USTGR + 16;

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/// Where Python's slice `buf[..i]` ends for a buffer of `len` bytes: a negative `i` counts from the end.
fn py_index(i: i64, len: usize) -> usize {
    if i < 0 {
        (i + len as i64).max(0) as usize
    } else {
        (i as usize).min(len)
    }
}

#[inline]
fn unpack_id(rid: u32) -> (u32, u32, u32) {
    let row = rid & ((1u32 << 20) - 1);
    let reg = (rid >> 20) & 0xff;
    let kind = (rid >> 28) & 0xf;
    (row, reg, kind)
}

#[inline]
fn mapped(newest: u32, slot: u64, slots: u64, keep_first: bool, sink: bool) -> bool {
    let n = newest as u64;
    if sink {
        n >= slot
    } else if keep_first {
        n == slot
    } else {
        slots > 0 && (n % slots) == slot
    }
}

#[inline]
fn make_slot_map_err(warp_i: u32, slot: u64, seq: u32) -> DecodeError {
    DecodeError {
        code: ERR_SLOT_MAP,
        warp_i,
        slot: slot as u32,
        seq,
        ..DecodeError::default()
    }
}

fn push_unique_capped(dst: &mut Vec<u32>, val: u32) {
    if !dst.contains(&val) {
        dst.push(val);
    }
}

/// The `size`-byte read main makes at `off` (Python's offset: a negative one counts from the buffer's
/// end), which does not fit the buffer: the glue repeats it, so struct raises main's own error.
fn short_read(off: i64, size: usize) -> DecodeError {
    DecodeError {
        code: ERR_SHORT_BUF,
        i64_a: off,
        u64_a: size as u64,
        ..DecodeError::default()
    }
}

/// The vector slot at `base`. Main reads the profile's whole 512 bytes there, past the layout's slot when
/// the layout's is smaller (a ustgr layout read as vector), so this does too.
fn decode_slot_vector(
    raw: &[u8],
    base: usize,
    slot: u64,
    slots: u64,
    warp_i: u32,
    keep_first: bool,
    sink: bool,
) -> Result<Option<PackedRecord>, DecodeError> {
    let Some(slot_bytes_slice) = raw.get(base..base + SLOT_BYTES_VECTOR) else {
        return Err(short_read(base as i64, SLOT_BYTES_VECTOR));
    };
    // Fast all-zero check (written buffers are typically mostly zeros).
    let mut any_nz: u64 = 0;
    let mut k = 0;
    while k < SLOT_BYTES_VECTOR {
        any_nz |= read_u64_le(slot_bytes_slice, k);
        k += 8;
    }
    if any_nz == 0 {
        return Ok(None);
    }

    let mut newest: u32 = 0;
    let mut any_written = false;
    let mut values = [0u32; LANES];
    let mut masks = [0u32; LANES];
    let mut rids = [0u32; LANES];
    let mut cnts = [0u32; LANES];

    for l in 0..LANES {
        let base = l * 16;
        let val = read_u32_le(slot_bytes_slice, base);
        let mask = read_u32_le(slot_bytes_slice, base + 4);
        let rid = read_u32_le(slot_bytes_slice, base + 8);
        let cnt = read_u32_le(slot_bytes_slice, base + 12);
        values[l] = val;
        masks[l] = mask;
        rids[l] = rid;
        cnts[l] = cnt;
        if rid != 0 && (!any_written || cnt > newest) {
            newest = cnt;
            any_written = true;
        }
    }
    if !any_written {
        return Ok(None);
    }

    let mut stored: u32 = 0;
    let mut id_vec: Vec<u32> = Vec::with_capacity(4);
    let mut mask_vec: Vec<u32> = Vec::with_capacity(4);
    for l in 0..LANES {
        if rids[l] != 0 && cnts[l] == newest {
            stored |= 1u32 << l;
            push_unique_capped(&mut id_vec, rids[l]);
            push_unique_capped(&mut mask_vec, masks[l]);
        }
    }

    if id_vec.len() != 1 || mask_vec.len() != 1 {
        id_vec.sort_unstable();
        mask_vec.sort_unstable();
        let mut err = DecodeError {
            code: ERR_LANE_DISAGREE,
            warp_i,
            slot: slot as u32,
            seq: newest,
            n_list_a: id_vec.len().min(4) as u32,
            n_list_b: mask_vec.len().min(4) as u32,
            ..DecodeError::default()
        };
        for (i, &v) in id_vec.iter().take(4).enumerate() {
            err.list_a[i] = v;
        }
        for (i, &v) in mask_vec.iter().take(4).enumerate() {
            err.list_b[i] = v;
        }
        return Err(err);
    }

    if !mapped(newest, slot, slots, keep_first, sink) {
        return Err(make_slot_map_err(warp_i, slot, newest));
    }

    let (row, reg, kind) = unpack_id(id_vec[0]);
    Ok(Some(PackedRecord {
        seq: newest,
        row,
        reg,
        kind,
        mask: mask_vec[0],
        stored,
        slot: slot as u32,
        lanes: values,
    }))
}

/// The ustgr slot at `base`: main reads its meta quad first, then its 32 lane words before the quad.
fn decode_slot_ustgr(
    raw: &[u8],
    base: usize,
    slot: u64,
    slots: u64,
    warp_i: u32,
    keep_first: bool,
    sink: bool,
) -> Result<Option<PackedRecord>, DecodeError> {
    let Some(slot_bytes_slice) = raw.get(base..base + SLOT_BYTES_USTGR_MIN) else {
        return Err(short_read((base + META_OFF_USTGR) as i64, 16));
    };
    let mask = read_u32_le(slot_bytes_slice, META_OFF_USTGR);
    let rid = read_u32_le(slot_bytes_slice, META_OFF_USTGR + 4);
    if rid == 0 {
        return Ok(None);
    }
    let cnt = read_u32_le(slot_bytes_slice, META_OFF_USTGR + 8);
    if !mapped(cnt, slot, slots, keep_first, sink) {
        return Err(make_slot_map_err(warp_i, slot, cnt));
    }
    let mut lanes = [0u32; LANES];
    for (l, slot_val) in lanes.iter_mut().enumerate() {
        *slot_val = read_u32_le(slot_bytes_slice, l * 4);
    }
    let (row, reg, kind) = unpack_id(rid);
    Ok(Some(PackedRecord {
        seq: cnt,
        row,
        reg,
        kind,
        mask,
        stored: mask,
        slot: slot as u32,
        lanes,
    }))
}

pub struct DecodedRings {
    pub err: DecodeError,
    pub warps: Vec<WarpMeta>,
    pub records: Vec<PackedRecord>,
    pub missing: Vec<u32>,
}

/// A decode that stops with `err` and hands back nothing else.
fn failed(err: DecodeError) -> DecodedRings {
    DecodedRings {
        err,
        warps: Vec::new(),
        records: Vec::new(),
        missing: Vec::new(),
    }
}

/// A decode that stops with `code` alone: `ERR_BAD_ARGS`, or `ERR_OFFSET_RANGE` for an offset that leaves
/// an i64, where main's unbounded integers read on and the glue runs main's code (LEGACY).
fn failed_with(code: u32) -> DecodedRings {
    failed(DecodeError {
        code,
        ..DecodeError::default()
    })
}

fn contiguous_check(
    start: u64,
    end: u64,
    recs: &[PackedRecord],
    partial: bool,
    warp_i: u32,
    missing_out: &mut Vec<u32>,
) -> Result<(), DecodeError> {
    let want_len = end.saturating_sub(start);
    let mut fast_ok = recs.len() as u64 == want_len;
    if fast_ok {
        for (idx, r) in recs.iter().enumerate() {
            if (r.seq as u64) != start + (idx as u64) {
                fast_ok = false;
                break;
            }
        }
    }
    if fast_ok {
        return Ok(());
    }

    // Two-pointer set difference between want=[start, end) and sorted recs.
    let mut missing: Vec<u32> = Vec::new();
    let mut extra: Vec<u32> = Vec::new();
    let mut cur = start;
    let mut i = 0usize;
    while i < recs.len() && cur < end {
        let s = recs[i].seq as u64;
        if s < cur {
            if !partial && (extra.is_empty() || *extra.last().unwrap_or(&u32::MAX) != recs[i].seq)
            {
                if extra.len() < 6 {
                    extra.push(recs[i].seq);
                }
            }
            while i < recs.len() && (recs[i].seq as u64) == s {
                i += 1;
            }
        } else if s == cur {
            cur += 1;
            while i < recs.len() && (recs[i].seq as u64) == s {
                i += 1;
            }
        } else {
            let gap_end = s.min(end);
            while cur < gap_end {
                if partial || missing.len() < 6 {
                    missing.push(cur as u32);
                } else {
                    cur = gap_end;
                    break;
                }
                cur += 1;
            }
        }
    }
    while cur < end {
        if partial || missing.len() < 6 {
            missing.push(cur as u32);
        } else {
            break;
        }
        cur += 1;
    }
    if !partial {
        while i < recs.len() && extra.len() < 6 {
            let s = recs[i].seq;
            if extra.last().copied() != Some(s) {
                extra.push(s);
            }
            i += 1;
        }
        let mut err = DecodeError {
            code: ERR_NOT_CONTIGUOUS,
            warp_i,
            u64_a: start,
            u64_b: end,
            n_list_a: missing.len().min(6) as u32,
            n_list_b: extra.len().min(6) as u32,
            ..DecodeError::default()
        };
        for (idx, &v) in missing.iter().take(6).enumerate() {
            err.list_a[idx] = v;
        }
        for (idx, &v) in extra.iter().take(6).enumerate() {
            err.list_b[idx] = v;
        }
        return Err(err);
    }

    missing_out.extend(missing);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn decode_rings(
    raw: &[u8],
    traced_rings: &[u32],
    ring_bytes: u64,
    slot_bytes: u64,
    status_off: i64,
    status_bytes: i64,
    rings_off_min: i64,
    profile_code: u32,
    keep_first: bool,
    partial: bool,
) -> DecodedRings {
    let mut warps = Vec::with_capacity(traced_rings.len());
    let mut all_records: Vec<PackedRecord> = Vec::new();
    let mut all_missing: Vec<u32> = Vec::new();

    // A ring smaller than its slot holds none: keep "newest" then reads no slot, as main does, but decode.py
    // sends keep "first" to main's code (which reads a tail at slot -1, a bug not ported), so only a bug
    // gets here
    if slot_bytes == 0 || (keep_first && ring_bytes < slot_bytes) {
        return failed_with(ERR_BAD_ARGS);
    }
    // main adds the ring size to offsets as an unbounded integer, so one past an i64 runs main's code
    let Ok(ring) = i64::try_from(ring_bytes) else {
        return failed_with(ERR_OFFSET_RANGE);
    };

    let slots = ring_bytes / slot_bytes;
    let data = if keep_first {
        slots.saturating_sub(1)
    } else {
        slots
    };
    let is_vector = profile_code == PROFILE_VECTOR;
    let mut ofs0: Option<i64> = None;

    for &ring_i in traced_rings {
        // The status offset, computed exactly as main's unbounded integers do: a product past an i64 that the
        // offset cancels reads where main reads, and an offset past an i64 runs
        // main's code. A stored document's negative guard_bytes makes a negative offset, which Python's
        // struct.unpack_from and slicing read from the buffer's end, so this does too.
        let so_exact = status_off as i128 + status_bytes as i128 * ring_i as i128;
        let Ok(so_py) = i64::try_from(so_exact) else {
            return failed_with(ERR_OFFSET_RANGE);
        };
        let so_i64 = if so_py < 0 { so_py + raw.len() as i64 } else { so_py };
        let so = so_i64 as usize;
        if so_i64 < 0 || so + 16 > raw.len() {
            return failed(short_read(so_py, 16));
        }
        // from here so_py lies in [-len, len - 16], so so_py + 16 cannot overflow
        let ring_lo = read_u32_le(raw, so);
        let buf_lo = read_u32_le(raw, so + 4);
        let idx = read_u32_le(raw, so + 8);
        let tag = read_u32_le(raw, so + 12);

        if tag != STATUS_MAGIC {
            // Python's any(raw[so:so + 16]): empty when the 16 bytes end the buffer (raw[-16:0])
            let (lo, hi) = (py_index(so_py, raw.len()), py_index(so_py + 16, raw.len()));
            let any_nz = lo < hi && raw[lo..hi].iter().any(|&b| b != 0);
            warps.push(WarpMeta {
                ring_idx: ring_i,
                seen: 0,
                status_note: if any_nz {
                    STATUS_NOTE_BAD_TAG
                } else {
                    STATUS_NOTE_NO_STATUS
                },
                bad_tag: tag,
                ring_off: -1,
                rec_offset: all_records.len() as u64,
                rec_count: 0,
                total: 0,
                lost: 0,
                missing_offset: all_missing.len() as u64,
                missing_count: 0,
                near_limit: 0,
                has_tail: 0,
                tail: PackedRecord::default(),
            });
            continue;
        }

        if idx != ring_i {
            return failed(DecodeError {
                code: ERR_STATUS_IDX,
                warp_i: ring_i,
                u64_a: idx as u64,
                ..DecodeError::default()
            });
        }

        let ofs = ring_lo.wrapping_sub(buf_lo) as u64;
        // ring_i rings in bytes; ofs (under 2^32) less that non-negative i64 cannot wrap
        let Some(rings_before) = (ring_i as i64).checked_mul(ring) else {
            return failed_with(ERR_OFFSET_RANGE);
        };
        let want0 = (ofs as i64) - rings_before;
        if let Some(base0) = ofs0 {
            if want0 != base0 {
                let Some(want_ofs) = base0.checked_add(rings_before) else {
                    return failed_with(ERR_OFFSET_RANGE);
                };
                return failed(DecodeError {
                    code: ERR_RING_OFFSET,
                    warp_i: ring_i,
                    u64_a: ofs,
                    i64_a: want_ofs,
                    ..DecodeError::default()
                });
            }
        } else {
            ofs0 = Some(want0);
            let min_off = rings_off_min;
            let Some(max_off) = min_off.checked_add(ring) else {
                return failed_with(ERR_OFFSET_RANGE);
            };
            if want0 < min_off || want0 >= max_off || (want0 & 15) != 0 {
                return failed(DecodeError {
                    code: ERR_RING0_ALIGN,
                    warp_i: ring_i,
                    i64_a: want0,
                    ..DecodeError::default()
                });
            }
        }

        // ofs is under 2^32 and ring_bytes at most i64::MAX, so the sum fits a u64
        if ofs + ring_bytes > raw.len() as u64 {
            return failed(DecodeError {
                code: ERR_RING_PAST_END,
                warp_i: ring_i,
                u64_a: ofs,
                ..DecodeError::default()
            });
        }

        let ofs_usize = ofs as usize;
        let sb_usize = slot_bytes as usize;
        let mut recs: Vec<PackedRecord> = Vec::new();

        for s in 0..data {
            let slot_off = ofs_usize + (s as usize) * sb_usize;
            let res = if is_vector {
                decode_slot_vector(raw, slot_off, s, slots, ring_i, keep_first, false)
            } else {
                decode_slot_ustgr(raw, slot_off, s, slots, ring_i, keep_first, false)
            };
            match res {
                Ok(Some(rec)) => recs.push(rec),
                Ok(None) => {}
                Err(e) => return failed(e),
            }
        }
        recs.sort_by_key(|r| r.seq);

        let mut tail_opt: Option<PackedRecord> = None;
        if keep_first && slots > 0 {
            let tail_off = ofs_usize + (data as usize) * sb_usize;
            let res = if is_vector {
                decode_slot_vector(raw, tail_off, data, slots, ring_i, true, true)
            } else {
                decode_slot_ustgr(raw, tail_off, data, slots, ring_i, true, true)
            };
            match res {
                Ok(t) => tail_opt = t,
                Err(e) => return failed(e),
            }
            if let Some(tail_rec) = tail_opt {
                if (tail_rec.seq as u64) == data {
                    recs.push(tail_rec);
                    tail_opt = None;
                }
            }
        }

        let mut total: u64 = 0;
        let mut lost: u64 = 0;
        let mut near_limit: u32 = 0;
        let missing_offset = all_missing.len() as u64;

        if !recs.is_empty() || tail_opt.is_some() {
            let newest = if let Some(ref tail_rec) = tail_opt {
                tail_rec.seq as u64
            } else {
                recs[recs.len() - 1].seq as u64
            };
            total = newest + 1;
            let (start, end) = if keep_first {
                let cap = if tail_opt.is_some() { data } else { slots };
                let e = (newest + 1).min(cap);
                lost = newest + 1 - e;
                (0u64, e)
            } else {
                let s = (newest + 1).saturating_sub(slots);
                lost = s;
                (s, newest + 1)
            };
            if partial && !keep_first {
                recs.retain(|r| (r.seq as u64) >= lost);
            }
            if let Err(e) = contiguous_check(start, end, &recs, partial, ring_i, &mut all_missing) {
                return failed(e);
            }
            if newest >= (1u64 << 31) {
                near_limit = 1;
            }
        }

        let rec_offset = all_records.len() as u64;
        let rec_count = recs.len() as u64;
        let missing_count = (all_missing.len() as u64) - missing_offset;
        all_records.extend(recs);

        warps.push(WarpMeta {
            ring_idx: ring_i,
            seen: 1,
            status_note: STATUS_NOTE_NONE,
            bad_tag: 0,
            ring_off: ofs as i64,
            rec_offset,
            rec_count,
            total,
            lost,
            missing_offset,
            missing_count,
            near_limit,
            has_tail: u32::from(tail_opt.is_some()),
            tail: tail_opt.unwrap_or_default(),
        });
    }

    DecodedRings {
        err: DecodeError {
            code: ERR_OK,
            ..DecodeError::default()
        },
        warps,
        records: all_records,
        missing: all_missing,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::PROFILE_USTGR;

    fn pack_id(row: u32, reg: u32, kind: u32) -> u32 {
        (row & 0xfffff) | ((reg & 0xff) << 20) | ((kind & 0xf) << 28)
    }

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn decode_vector_and_wrap() {
        let ring_bytes = 8192usize; // 16 slots * 512 bytes
        let slot_bytes = 512usize;
        let guard = 64usize;
        let header = 64usize;
        let status_off = guard + header;
        let rings_off_min = status_off + 16;
        let ring0 = (rings_off_min + ring_bytes - 1) & !(ring_bytes - 1);
        let mut raw = vec![0u8; rings_off_min + ring_bytes * 2];

        write_u32(&mut raw, status_off, ring0 as u32 + 0x1000);
        write_u32(&mut raw, status_off + 4, 0x1000);
        write_u32(&mut raw, status_off + 8, 0);
        write_u32(&mut raw, status_off + 12, STATUS_MAGIC);

        let rid = pack_id(7, 3, 1);
        // Write 18 records so slots 0 and 1 roll over once (total 18, lost 2, seqs 2..17)
        for seq in 0u32..18 {
            let slot = (seq as usize) % 16;
            let so = ring0 + slot * slot_bytes;
            for l in 0..32usize {
                write_u32(&mut raw, so + l * 16, seq * 100 + l as u32);
                write_u32(&mut raw, so + l * 16 + 4, 0xffff_ffff);
                write_u32(&mut raw, so + l * 16 + 8, rid);
                write_u32(&mut raw, so + l * 16 + 12, seq);
            }
        }

        let out = decode_rings(
            &raw,
            &[0],
            ring_bytes as u64,
            slot_bytes as u64,
            status_off as i64,
            16,
            rings_off_min as i64,
            PROFILE_VECTOR,
            false,
            false,
        );
        assert_eq!(out.err.code, ERR_OK);
        assert_eq!(out.warps.len(), 1);
        assert_eq!(out.warps[0].total, 18);
        assert_eq!(out.warps[0].lost, 2);
        assert_eq!(out.records.len(), 16);
        assert_eq!(out.records[0].seq, 2);
        assert_eq!(out.records[15].seq, 17);
        assert_eq!(out.records[15].lanes[5], 1705);
    }

    #[test]
    fn decode_ustgr_keep_first_exact_boundary_and_overflow() {
        let ring_bytes = 4096usize; // 16 slots * 256 bytes
        let slot_bytes = 256usize;
        let status_off = 128usize;
        let rings_off_min = 160usize;
        let ring0 = (rings_off_min + ring_bytes - 1) & !(ring_bytes - 1);
        let mut raw = vec![0u8; rings_off_min + ring_bytes * 2];

        write_u32(&mut raw, status_off, ring0 as u32);
        write_u32(&mut raw, status_off + 4, 0);
        write_u32(&mut raw, status_off + 8, 0);
        write_u32(&mut raw, status_off + 12, STATUS_MAGIC);

        let rid = pack_id(4, 2, 2);
        // Write exact 16 slots (0..15): seq 15 lands in sink slot and gets folded into recs.
        for seq in 0u32..16 {
            let so = ring0 + (seq as usize) * slot_bytes;
            for l in 0..32usize {
                write_u32(&mut raw, so + l * 4, seq + l as u32);
            }
            write_u32(&mut raw, so + META_OFF_USTGR, 0xff);
            write_u32(&mut raw, so + META_OFF_USTGR + 4, rid);
            write_u32(&mut raw, so + META_OFF_USTGR + 8, seq);
        }

        let exact = decode_rings(
            &raw,
            &[0],
            ring_bytes as u64,
            slot_bytes as u64,
            status_off as i64,
            16,
            rings_off_min as i64,
            PROFILE_USTGR,
            true,
            false,
        );
        assert_eq!(exact.err.code, ERR_OK);
        assert_eq!(exact.warps[0].has_tail, 0);
        assert_eq!(exact.warps[0].lost, 0);
        assert_eq!(exact.records.len(), 16);

        // Overwrite sink slot with seq=20 -> keep 0..14 (15 records), tail seq=20, lost=6.
        let sink = ring0 + 15 * slot_bytes;
        write_u32(&mut raw, sink + META_OFF_USTGR + 8, 20);
        let over = decode_rings(
            &raw,
            &[0],
            ring_bytes as u64,
            slot_bytes as u64,
            status_off as i64,
            16,
            rings_off_min as i64,
            PROFILE_USTGR,
            true,
            false,
        );
        assert_eq!(over.err.code, ERR_OK);
        assert_eq!(over.warps[0].has_tail, 1);
        assert_eq!(over.warps[0].tail.seq, 20);
        assert_eq!(over.warps[0].total, 21);
        assert_eq!(over.warps[0].lost, 6);
        assert_eq!(over.records.len(), 15);
    }

    #[test]
    fn a_read_past_the_buffer_names_its_offset_and_size() {
        // a vector read of 256-byte slots: slot 1 at 768 reads 512 bytes from a 1024-byte buffer
        let mut raw = vec![0u8; 1024];
        write_u32(&mut raw, 0, 512);
        write_u32(&mut raw, 12, STATUS_MAGIC);
        raw[768] = 1;
        let out = decode_rings(&raw, &[0], 512, 256, 0, 16, 16, PROFILE_VECTOR, false, false);
        assert_eq!((out.err.code, out.err.i64_a, out.err.u64_a), (ERR_SHORT_BUF, 768, 512));

        // a status record 8 bytes before the buffer's end
        let out = decode_rings(&raw, &[0], 512, 256, -8, 16, 16, PROFILE_VECTOR, false, false);
        assert_eq!((out.err.code, out.err.i64_a, out.err.u64_a), (ERR_SHORT_BUF, -8, 16));
    }

    #[test]
    fn a_ring_smaller_than_its_slot_reads_no_slot_under_keep_newest() {
        // a 256-byte ring of 512-byte vector slots, seen at 256 with a nonzero byte where a slot would be
        let mut raw = vec![0u8; 1024];
        write_u32(&mut raw, 0, 256);
        write_u32(&mut raw, 12, STATUS_MAGIC);
        raw[300] = 1;
        let out = decode_rings(&raw, &[0], 256, 512, 0, 16, 16, PROFILE_VECTOR, false, false);
        assert_eq!(out.err.code, ERR_OK);
        assert_eq!((out.warps[0].seen, out.warps[0].total, out.records.len()), (1, 0, 0));
        // keep "first" stays on main's code (decode.py), so the crate refuses it
        let out = decode_rings(&raw, &[0], 256, 512, 0, 16, 16, PROFILE_VECTOR, true, false);
        assert_eq!(out.err.code, ERR_BAD_ARGS);
    }

    #[test]
    fn offsets_are_exact_and_one_past_an_i64_stops_the_decode() {
        let mut raw = vec![0u8; 2048];
        // Ring 2's stride product leaves an i64, and the offset cancels it to -80, which
        // holds a status naming warp 0 (main's refusal); a saturated product read -64 instead
        let n = raw.len();
        write_u32(&mut raw, n - 80 + 8, 0);
        write_u32(&mut raw, n - 80 + 12, STATUS_MAGIC);
        let (so, sb) = (i64::MAX - 63, -(1i64 << 62) - 8);
        let out = decode_rings(&raw, &[2], 512, 512, so, sb, 0, PROFILE_VECTOR, false, false);
        assert_eq!((out.err.code, out.err.warp_i, out.err.u64_a), (ERR_STATUS_IDX, 2, 0));
        // Ring 3's status offset is 146 - 2^62 exactly, a read before the buffer
        let (so, sb) = (i64::MAX - 99, 82 - (1i64 << 62));
        let out = decode_rings(&raw, &[2, 3], 8192, 512, so, sb, 0, PROFILE_VECTOR, false, false);
        assert_eq!((out.err.code, out.err.i64_a), (ERR_SHORT_BUF, 146 - (1i64 << 62)));
        // a status offset past an i64, a ring size past one, and a ring window's end past one
        let out = decode_rings(&raw, &[3], 512, 512, i64::MAX, 1, 0, PROFILE_VECTOR, false, false);
        assert_eq!(out.err.code, ERR_OFFSET_RANGE);
        let out = decode_rings(&raw, &[], u64::MAX, 512, 0, 16, 16, PROFILE_VECTOR, false, false);
        assert_eq!(out.err.code, ERR_OFFSET_RANGE);
        write_u32(&mut raw, 0, 1024);
        write_u32(&mut raw, 12, STATUS_MAGIC);
        let out = decode_rings(&raw, &[0], 512, 512, 0, 16, i64::MAX - 8, PROFILE_VECTOR, false, false);
        assert_eq!(out.err.code, ERR_OFFSET_RANGE);
    }
}
