# Chapter 09 — System, Texture, Surface & Miscellaneous (`09_system_texture_misc`, 21 Ops)

This chapter covers all 21 texture/surface (`TEX`, `TLD`, `TLD4`, `TMML`, `TXD`, `TXQ`, `SULD`, `SUST`, `SUATOM`, `SURED`, `SUQUERY`), graphics attribute (`AL2P`, `ALD`, `AST`, `IPA`, `ISBERD`, `ISBEWR`, `OUT`), pixel/footprint (`PIXLD`, `FOOTPRINT`), and internal HIR instructions across `sm_75`..`sm_120a`.

---

## 1. Texture, Surface & Attribute Notes

| Subgroup | Mnemonics | Notes & Performance Considerations |
|---|---|---|
| Texture Sampling | `TEX`, `TLD`, `TLD4`, `TMML`, `TXD`, `TXQ`, `FOOTPRINT` | Hardware bilinear filtering (`TEX`), integer texel fetch (`TLD`), and 2x2 gather (`TLD4`) pass through the `TEX` unit + L1 texture cache (`W` scoreboard required). Linear compute buffers via `LDG.E.CONSTANT` or `UTMALDG` (`TMA`) usually beat `TEX`/`TLD` unless hardware clamping/wrapping or normalized coordinates are required. |
| Surface I/O | `SULD`, `SUST`, `SUATOM`, `SURED`, `SUQUERY` | Typed 1D/2D/3D surface load/store/atomic ops (`SUST` variants with joint coordinate encodings expand into tens of thousands of `sm_103a` schema entries). |
| Graphics / Internal | `AL2P`, `ALD`, `AST`, `IPA`, `ISBERD`, `ISBEWR`, `OUT`, `PIXLD`, `__HIR0X1E0` | Graphics/shader-stage I/O (`ALD`/`AST` fault on compute kernels, confirmed `sm-illegal` in compute `silicon_legality.json`). Never emit internal `__HIR*` pseudo-opcodes. |

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:09_system_texture_misc -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `TEX` | all 7 | `tex` | - / - | AOFFI, B, DC, DXY, EF, EL, EU, F16, ... | `P, R, R, R, R, UR, UR, CONST, I`; `P, R, R, R, R, UR, CONST, I` | D = texture(tex, coords) |
| `TLD` | all 7 | `tex` | - / - | AOFFI, B, CL, EF, EL, EU, F16, LL, ... | `P, R, R, R, R, UR, CONST, I`; `P, R, R, R, R, UR, UR, CONST, I` | D = texel_load(tex, coords) |
| `TLD4` | all 7 | `tex` | - / - | A, AOFFI, B, DC, EF, EL, EU, F16, ... | `P, R, R, R, R, UR, CONST, I`; `P, R, R, R, R, UR, UR, CONST, I` | D = tex_gather4(tex, coords) |
| `TXD` | all 7 | `tex` | - / - | AOFFI, B, EF, EL, EU, F16, LC, LU, ... | `P, R, R, R, R, UR, CONST, I`; `P, R, R, R, R, UR, UR, CONST, I` | D = texture_grad(tex, coords, ddx, ddy) |
| `TXQ` | all 7 | `tex` | - / - | B, NODEP | `R, R, R, CONST, I`; `R, R, R, CONST, UR, CONST, I` | D = texture_query(tex) |
| `TMML` | all 7 | `tex` | - / - | B, DXY, LOD, NDV, NODEP | `R, R, R, R, CONST, I`; `R, R, R, R, UR, CONST, I` | D = tex_mipmap_level(tex, coords) |
| `FOOTPRINT` | all 7 | `tex` | - / - | B, COARSE, DXY, LB, LC, LL, LZ, NDV, ... | `P, R, R, R, R, CONST`; `P, R, R, R, R, UR, CONST` | D = texture_footprint(coords) |
| `PIXLD` | all 7 | `tex` | - / - | CENTROID_OFFSET, COVMASK, INNER_COVERAGE, MY_INDEX | `R, P` | D = pixel_load(addr) |
| `SULD` | all 7 | `tex` | - / - | 128, 1D, 1D_ARRAY, 1D_BUFFER, 2D, 2D_ARRAY, 3D, 64, ... | `P, R, R, R, UR`; `P, R, R, UR, UR` | D = surf_load(surf, coords) |
| `SUST` | all 7 | `tex` | - / - | 128, 1D, 1D_ARRAY, 1D_BUFFER, 2D, 2D_ARRAY, 3D, 64, ... | `R, R, R, UR`; `R, R, UR, UR` | surf_store(surf, coords, A) |
| `SUATOM` | all 7 | `tex` | - / - | 1D, 1D_ARRAY, 1D_BUFFER, 2D, 2D_ARRAY, 3D, 64, ADD, ... | `P, R, R, R, R, UR`; `P, R, R, R, UR, UR` | D = surf_atom(surf, coords, B) |
| `SURED` | all 7 | `tex` | - / - | 1D, 1D_ARRAY, 1D_BUFFER, 2D, 2D_ARRAY, 3D, ADD, AND, ... | `R, R, R, UR`; `R, R, UR, UR` | surf_reduce(surf, coords, B) |
| `SUQUERY` | sm_89+ | `tex` | - / - | 1D, 1D_ARRAY, 1D_BUFFER, 2D, 2D_ARRAY, 3D, BA, UAI | `P, R, R, CONST, R, UR`; `P, R, R, CONST, R, UR, UR` | D = surf_query(surf) |
| `AL2P` | all 7 | `adu` | - / - | 128, 64, 96, O | `R, R, I, I` | D = physical address of attribute A |
| `ALD` | all 7 | `alu` | - / - | 128, 64, 96, O, P, PHYS | `R, a[RI], CONST`; `R, a[RI], R` | D = attr[A] |
| `AST` | all 7 | `-` | - / - | 128, 64, 96, P | `a[RI], R, CONST`; `a[URI], R, R` | attr[A] = B |
| `IPA` | all 7 | `alu` | - / - | CENTROID, CONSTANT, OFFSET, PASS, STATE | `R, P, a[I], R`; `R, P, a[I], I` | Interpolate a shader attribute |
| `ISBERD` | all 7 | `adu` | - / - | 32, ATTR, O, PATCH, PRIM, SKEW, U16 | `R, RI` | D = shared_buf[addr] |
| `ISBEWR` | all 7 | `adu` | - / - | 32, ATTR, O, SKEW, U16 | `RI, R` | shared_buf[addr] = A |
| `OUT` | all 7 | `adu` | - / - | CUT, EMIT, EMIT_THEN_CUT, FINAL | `R, CONST, R, R, CONST`; `R, R, I` | emit graphics output |
| `__HIR0X1E0` | sm_75 | `misc (on sm_75)` | - / - | - | `` | internal HIR opcode 0x1E0 |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
TLD.B.LZ.EF P1, R2, R3, R4, R5, 1D, 0x0 ;          // sm_100a
NOP ;
SUQUERY.1D P1, R2, [R3], COMP_STATUS, R5 ;         // sm_100a
```
