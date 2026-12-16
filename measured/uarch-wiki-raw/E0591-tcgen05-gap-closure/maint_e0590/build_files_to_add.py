"""build_files_to_add.py : writes files_to_add.json (items 3-6 of the E0590 maintenance list).
dest paths are relative to the follow-up record wiki/experiments/E0591-tcgen05-gap-closure/ (it was numbered E0590 when the
task was written; renumbered 2026-10-12 23:32, commit 1a3c8a37 of the private record archive). Pinned files are listed with the sha256 and byte count of
the E0590 pin, and the xz (preset 9e) size measured by pinned_audit.py; '.xz' in a dest means: commit `xz -9e` of the source."""
import hashlib, json, os

M = os.path.dirname(os.path.abspath(__file__))
SP = '<scratch>'
TC5 = SP + '/tc5'
RV = '/tmp/review2_num2'
audit = {f"{e['topic']}/{e['path']}": e for e in json.load(open(os.path.join(M, 'pinned_audit.json')))['entries']}
out = []


def add(item, src, dest, why, **kw):
    d = dict(item=item, src_path=src, dest_relpath_in_E0591=dest, why=why)
    if os.path.isfile(src):
        b = open(src, 'rb').read(); d['bytes'] = len(b); d['sha256'] = hashlib.sha256(b).hexdigest()
    else:
        d['missing'] = True
    d.update(kw); out.append(d)


def pinned(item, key, why, dest=None):
    e = audit[key]
    add(item, e['src'], dest or f'e0590_pinned/{key}.xz', why, pin_sha256_matches=e['sha_match'], xz_bytes=e['xz_bytes'],
        commit_as='xz -9e of src (sha256 of the decompressed file = the E0590 pin)' + ('; PICKLE: convert to JSON/npz or load only after the sha256 check' if '.pkl' in key else ''),
        over_1MB_after_xz=e['xz_bytes'] > 1_000_000)


# ---- item 3: H-M3 recomputation -------------------------------------------------------------------------------
add(3, f'{M}/recompute_hm3.py', 'maint_e0590/recompute_hm3.py', 'Re-derives the 14 two-CTA rates.json cells by the record rule (OLS of CTA-median rungs / divisor) from rates.json AND from x_misc2/raw/raw_two*_0.json; source of the ERRATUM table.')
add(3, f'{M}/hm3_recomputed.json', 'maint_e0590/hm3_recomputed.json', 'Output of recompute_hm3.py: old vs new per-SM cy for the 14 cells, raw cross-checks, diagnostics.')
# ---- item 1: README statement checks --------------------------------------------------------------------------
add(1, f'{M}/check_item1.py', 'maint_e0590/check_item1.py', 'Re-checks the five still_open misc2 README statements (.ws M64 row, i8 N%16==8, .ws N tried per form/kind/M, TS single law, LDTM-poll) against committed stores.')
add(1, f'{M}/item1_checks.json', 'maint_e0590/item1_checks.json', 'Output of check_item1.py; the numbers in ERRATUM entries 1-5.')
# ---- item 4: reviewer-only (double-dagger) numbers --------------------------------------------------------------
lib = 'library module of the x_num2 reviewer model (imported by every double-dagger script); hard-codes X = the scratch x_num2 path and sys.path /tmp/review2_num2, so commit verbatim and set X to the record path when re-running'
for f, why in [('mylaw.py', 'independent dense-float model (no n2lib import); ' + lib),
               ('load.py', 'decodes raw/eN_*.json and eN_cases.pkl; ' + lib),
               ('score.py', 'predict()/P_() scoring helpers; ' + lib),
               ('run_law.py', 'writes my_retro.json: the reviewer reproduction of 737,280/737,280 (README line 2044)'),
               ('run_alt.py', 'writes my_alts.json: C-RNE/C-floor, F24/F26, term_rne, clamp and NaN alternatives (README lines 1928 [0x7f as 480: 4170], 1978, 1979, 1981 [256 NaN cells = 4 rows], 2054-2059, 2065 [not-in-anchor 6400], 2142, 2620)'),
               ('extra_checks.py', 'writes extra_checks.json (README lines 1963, 1989, 2047, 2062, 2152-2157, 2178, 2207): tf32 A-only/B-only 288/236, f16acc high-C 18, IEEE -0 census 1024/2048/32/2, no -0 in 90 dumps, subnormal RNE 4380/3809, zero-C 3869/6144, i8 wrong-signedness <= 79, TS==SS with smem A present'),
               ('census.py', 'stdout only (output captured in review_num2/out/census.out): e4m3 0x7f 1326 / 0xff 1751, e5m2 0x7d/0x7e/0x7f/0xfe 561/438/510/220 (README lines 1928-1929)'),
               ('fmtalt.py', 'stdout only (review_num2/out/fmtalt.out): format code 2 read as e4m3 or e5m2 scores 0 (README line 1903)'),
               ('more.py', 'stdout only (review_num2/out/more.out): products-floor 1531 (line 2059), subnormal C at -127 7936 (line 2065), intermediate overflow 14/14 exact rational recount (line 2177)')]:
    add(4, f'{RV}/{f}', f'review_num2/{f}', why)
for f, why in [('my_retro.json', 'reviewer retrodiction, 90 dumps x 8192 + TOTAL 737,280/737,280'),
               ('my_alts.json', 'reviewer alternative-model scores for 90 dumps (most double-dagger numbers)'),
               ('extra_checks.json', 'reviewer census/extra checks (double-dagger numbers listed for extra_checks.py)')]:
    add(4, f'{RV}/{f}', f'review_num2/{f}', why)
for f in ('census.out', 'fmtalt.out', 'more.out'):
    add(4, f'{M}/dagger_rerun/{f}', f'review_num2/out/{f}', f'Captured stdout of the 2026-10-12 CPU re-run of {f[:-4]}.py (python3 -B, unchanged script); the double-dagger numbers it prints were never saved before; all reproduce.')
pinned(4, 'x_num2/raw/e1_0.json', 'e1 raw dump (sha256-only in E0590): input of every e1 double-dagger number (c_small_*, c_dom_bf16, special_*, subnormal_out_bf16, f16acc_f16in_C) and of E0590 x_num2/retro_result.json')
for t in range(1, 8):
    pinned(4, f'x_num2/e{t}_cases.pkl', f'e{t} case inputs (A, B, C, idesc, mode, models; sha256-only in E0590). load.py, x_num2/retro.py and every x_num2 score need them. casesN.py (seeded) regenerates the data, but patch_models.py later rewrote e1/e3 model lists, so a regenerated pickle will not match the pin byte-for-byte')
# ---- item 5: uncommitted producers, recovered from session transcripts ------------------------------------------
add(5, f'{M}/recovered/run_rl_ldtm_edit2.py', 'e0590_producers/gen/run_rl_ldtm_edit2.py', 'Producer of E0590 gen/rl_ldtm.json, recovered verbatim from the session transcript (2026-10-11T12:54:13Z). It ran rl_ldtm_edit2.cubin (LDTM wait mask cleared), which answers "which cubin ran is not recorded" (README lines 149, 3496). Needs GPU to re-run.')
add(5, f'{M}/recovered/coll103_model_producer.py', 'e0590_producers/x_b300/coll103_model_producer.py', 'Producer of E0590 x_b300/coll103_model.json + coll103_table.md, recovered verbatim (2026-10-12T14:23:54Z). Re-run on CPU against the record: both outputs byte-identical (recovered/verify_coll103/).')
add(5, f'{M}/recovered/cg2_vs_b200_producer.py', 'e0590_producers/x_b300/cg2_vs_b200_producer.py', 'Producer of E0590 x_b300/cg2_vs_b200.json, recovered verbatim (2026-10-12T14:36:58Z). Re-run on CPU: JSON identical ({hits 15, misses []}); its cg2_table.md differs from the committed one, which a later command rewrote.')
add(5, f'{M}/recovered/provenance.json', 'e0590_producers/provenance.json', 'Transcript file, line, timestamp and tool_use_id of each recovered heredoc.')
for f in ('verify_coll103/coll103_model.json', 'verify_coll103/coll103_table.md', 'verify_cg2/cg2_vs_b200.json', 'verify_cg2/cg2_table.md'):
    add(5, f'{M}/recovered/{f}', f'e0590_producers/verify/{f}', 'Output of the CPU re-run of the recovered producer against the E0590 inputs (for the identity check).')
# ---- item 6: sha256-pinned files that carry cited numbers -------------------------------------------------------
add(6, f'{M}/pinned_audit.py', 'maint_e0590/pinned_audit.py', 'Audits all 310 sha256 pins of E0590: existence, sha256, size, kind, README citations, xz size.')
add(6, f'{M}/pinned_audit.json', 'maint_e0590/pinned_audit.json', 'Output of pinned_audit.py (2026-10-12): 310/310 present in scratch with matching sha256.')
for s in (3, 4, 5, 6):
    pinned(6, f'gen/sem{s}_outs.pkl', f'sem{s} TMEM dump: deciding evidence for H-16 and the sec. 4.1-4.3 provenance gap (README lines 348, 363, 389, 877, 1885)')
for n in ('res_grid', 'res_grid2', 'res_ts4', 'res_layout', 'res_legal_n', 'res_legal_kind', 'res_legal_sp', 'res_odd'):
    pinned(6, f'x_cg2b/{n}.json', f'Full per-cell file. E0590 already holds x_cg2b/{n}.compact.json (identical except ping_off/ping_rtt cut to 16 of 74 entries and stamp_iv_cl0/stamp_iv_med to 16 of 32), so H-14/H-15 re-derive in-record (README lines 186, 363, 387, 388, 891 still call these files sha256-only); the full file restores the per-SM ping/stamp arrays')
for n in ('tc5_mm2_lat_dis.json', 'tc5x_misc2_1_dis.json', 'tc5x_misc2_7_dis.json'):
    pinned(6, f'x_misc2/dis/{n}', 'Disassembly behind the i_ss +6 scheduler-artifact verdict and the 14-cy LDTM poll-frame offset (README lines 278, 306, 312, 315, 354, 1316, 1733, 1747, 4217, 4232)')
pinned(6, 'x_tmcp2/raw_tl.json', 'TMEM ladder raw behind H-11 (README lines 363, 384, 2668); xz exceeds 1,000,000 B: needs sign-off or a compact per-rung extract')
pinned(6, 'x_tmcp2/raw_tl_pad.json', 'TMEM padded-ladder raw (README lines 280, 356, 2668); xz exceeds 1,000,000 B: needs sign-off or a compact extract')
for n in ('exp2C.json', 'expWS.json', 'expX1.json', 'expSF2.json', 'expL3ref_bf16_M128_sp0_m257_h_ss.pkl', 'expL3ref_e4m3_M128_sp0_m257_q_ss.pkl'):
    pinned(6, f'x_sparse/{n}', 'Cited by README lines 892-893 as evidence held only by sha256 (sparse legality, metadata column 257 trap dumps)')
pinned(6, 'x_blockscale/exp16.pkl', 'Only source of the full-cell exp16 accumulator scores (README line 1890)')
pinned(6, 'x_blockscale/exp9_arith.pkl', 'Only source of the per-32-element LAW-O alternative (README lines 1891, 2305)')
pinned(6, 'x_scaled/raw/p2_dinit_outs.pkl.z', 'Only source of the 5/8192 model-free discrimination count (README lines 1892, 2447)')
pinned(6, 'x_alloc/tc5x_alloc_0.cubin', 'Cubin whose ELF EIATTR 0x4f values are reported in README line 792')
add(0, f'{M}/erratum_maint.md', 'maint_e0590/erratum_maint.md', 'The ERRATUM text to append to E0590 README; kept in E0591 with its evidence.')
add(0, f'{M}/build_files_to_add.py', 'maint_e0590/build_files_to_add.py', 'Writes this list (files_to_add.json) from pinned_audit.json and the maint/ outputs.')
json.dump(out, open(os.path.join(M, 'files_to_add.json'), 'w'), indent=1)
print(len(out), 'entries;', sum(1 for d in out if d.get('missing')), 'missing;', sum(d.get('xz_bytes', d.get('bytes', 0)) for d in out), 'B to commit (xz where pinned)')
