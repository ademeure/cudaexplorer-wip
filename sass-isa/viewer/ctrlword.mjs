// Control-word readout — the one piece of client-side bit decoding the viewer
// computes locally. All instruction decoding is server-side (/api/decode).
//
// Bits 105-121 hold the fixed scheduling control word: stall [105,4], yield
// [109,1], write barrier [110,3], read barrier [113,3], wait mask [116,6]
// (app/kernel.js CTRL_BITS, the engine's assembler control_word). Reuse bits
// [122,4] are not shown here.
//
// A schema's control_code.fields name the two barrier windows the other way
// round: its `r-bar` is [110,3], the write barrier, and its `w-bar` is
// [113,3], the read barrier. CTRL_FIELDS stands in for a schema's fields, so
// it keeps the schema's names, and the readout prints R from `w-bar` and W
// from `r-bar`. server/decode.py `_ctrl_str` and explain_core.py follow the
// same names and the same fallback rule.

const CTRL_FIELDS = {
  stall: [105, 4],
  y: [109, 1],
  'r-bar': [110, 3],
  'w-bar': [113, 3],
  'b-mask': [116, 6],
};

export function decodeCtrlBlock(ic, fields) {
  if (ic == null) return '';
  // The schema's windows only when it has every one the readout reads.
  const complete = fields && Object.keys(CTRL_FIELDS).every(k => fields[k] != null);
  const f = complete ? fields : CTRL_FIELDS;
  const get = ([start, len]) => Number((ic >> BigInt(start)) & ((1n << BigInt(len)) - 1n));
  const stall = String(get(f.stall)).padStart(2, '0');
  const yld = get(f.y) === 0 ? 'Y' : '-';
  const barrier = v => v === 7 ? '-' : String(v);
  const readBar = barrier(get(f['w-bar']));
  const writeBar = barrier(get(f['r-bar']));
  const bmask = get(f['b-mask']);
  let bstr = '';
  for (let i = 0; i < 6; i++) bstr += (bmask & (1 << i)) ? String(i) : '-';
  return `B${bstr}:R${readBar}:W${writeBar}:${yld}:S${stall}`;
}
