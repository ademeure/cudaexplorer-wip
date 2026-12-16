// Hex spelling, byte-order provenance and decode response adoption. Transport is supplied by the mount.
export function parseHexBlob(text) {
  if (!text) return { ok: false, error: 'empty input' };
  const src = String(text).toLowerCase();

  // Two strategies. A, structured dump: explicit 16- or 32-char `0x` literals present, keep ONLY those
  // (drops short immediates, address comments, hex letters in mnemonics). B, raw blob: no structured hits,
  // the whole input is hex.
  const structured = [...src.matchAll(/\b0x([0-9a-f]{16}|[0-9a-f]{32})\b/g)] .map(m => m[1]);

  // PER-CHUNK format provenance -> byte order, consumed fail-closed by hexDecodeRequestBody: a 32-char
  // literal is a big-endian ic, a PAIR of 16-char literals an nvdisasm lo||hi pair. Recorded per chunk so
  // one paste can mix formats. Unattributable chunks answer null and take the server's auto-order.
  let stripped, strategy;
  let shortNote = null;
  const chunkOrders = [];
  if (structured.length) {
    stripped = structured.join('');
    strategy = 'structured (0x… 16/32-char literals)';
    // Pair literals in paste order. A dangling 16-char word before a 32-char literal breaks alignment, so
    // drop ALL provenance: decode still works via auto-order.
    let pendingLo = false;
    for (const lit of structured) {
      if (lit.length === 32) {
        if (pendingLo) { chunkOrders.length = 0; break; }
        chunkOrders.push('be');
      } else if (!pendingLo) pendingLo = true;
      else { chunkOrders.push('nsight'); pendingLo = false; }
    }
  } else {
    // Strip only a 0x that no hex digit precedes: a bare word may contain "0x" or "0b" as digits.
    let s = src.replace(/(?<![0-9a-f])0x/g, ' ').replace(/([0-9a-f])h\b/g, '$1');
    stripped = s.replace(/[^0-9a-f]/g, '');
    strategy = 'raw (strip non-hex)';
    // One bare hex number under 32 digits is the app's own ic grammar minus leading zeros: zero-extend it.
    // Only a SINGLE token takes this path. A binary-looking 0b token stays BINARY ('b' is also a hex digit).
    const soloTok = src.trim();
    const solo = /^0b[01]*$/.test(soloTok) ? null : soloTok.match(/^(?:0x)?([0-9a-f]{1,31})$/);
    if (solo) {
      stripped = solo[1].padStart(32, '0');
      strategy = 'short bare hex (zero-extended to 128-bit BE)';
      chunkOrders.push('be');
      shortNote = `input had ${solo[1].length} hex digits — zero-extended `
        + 'to one 128-bit big-endian instruction. If this was half of an '
        + 'nvdisasm /* 0x… */ comment pair, paste both words.';
    }
    // Bare 32-hex words are the editor display form, each big-endian. Anything else stays auto-order.
    const words = src.trim().split(/\s+/);
    if (words.length && words.every(w => /^[0-9a-f]{32}$/.test(w))) { for (const w of words) chunkOrders.push('be'); }
  }

  if (!stripped.length) { return { ok: false, error: 'no hex digits found', strategy }; }
  // Dangling tail: decode the complete prefix and surface the leftover as a warning.
  const dangling = stripped.length % 32;
  let warning = shortNote;
  if (dangling) {
    const tailPreview = stripped.slice(-dangling);
    const complete = Math.floor(stripped.length / 32);
    warning = `${dangling} dangling hex digit${dangling === 1 ? '' : 's'} at end — not enough for a full 128-bit instruction. Decoded the first ${complete} complete instruction${complete === 1 ? '' : 's'} and dropped the tail (${tailPreview}).`;
    stripped = stripped.slice(0, stripped.length - dangling);
  }
  if (!stripped.length) {
    return {
      ok: false,
      error: `input has only ${dangling} hex digit${dangling === 1 ? '' : 's'} — need at least 32 (one 128-bit instruction). Parse strategy: ${strategy}.`,
      strategy,
    };
  }
  const icList = [];
  for (let i = 0; i < stripped.length; i += 32) {
    const chunk = stripped.slice(i, i + 32);
    // Three 128-bit readings of the same 32 hex chars: NS = nvdisasm pair (first 16 lo, next 16 hi),
    // BE = one big-endian integer as `ic_hex` stores it, LE = memory-order bytes for hex-viewer pastes.
    const loHex = chunk.slice(0, 16);
    const hiHex = chunk.slice(16, 32);
    const icNS = (BigInt('0x' + hiHex) << 64n) | BigInt('0x' + loHex);
    const icBE = BigInt('0x' + chunk);
    const icLE = hexToBigInt(chunk);
    icList.push({
      fullHex: chunk,
      // Default display is NS; the decode step may rewrite loHex/hiHex if another wins.
      loHex, hiHex,
      candidates: [
        { label: 'NSight lo||hi', ic: icNS },
        { label: 'big-endian int', ic: icBE },
        { label: 'memory-order LE', ic: icLE },
      ],
      impliedOrder: chunkOrders[i / 32] || null,
    });
  }
  return { ok: true, icList, stripped, warning, strategy };
}

const HD_ORDER_LABELS = {
  nsight: 'NSight lo||hi',
  be: 'big-endian int',
  le: 'memory-order LE',
};

export function hexDecodeRequestBody(chunk) {
  const body = { hex: chunk.fullHex };
  if (chunk.impliedOrder) body.order = chunk.impliedOrder;
  else body.auto_order = true;
  return body;
}

export async function decodeHexChunk(chunk, request, arch = {}) {
  const d = await request('/api/decode',
    { ...hexDecodeRequestBody(chunk), ...arch });
  if (!d.ok) throw new Error(d.error || 'decode failed');
  const usedLabel = HD_ORDER_LABELS[d.used_order] || d.used_order;
  const cand = chunk.candidates.find(c => c.label === usedLabel) || chunk.candidates[0];
  const lo = cand.ic & ((1n << 64n) - 1n);
  const hi = (cand.ic >> 64n) & ((1n << 64n) - 1n);
  const info = {
    schemaDecode: d.matched ? d.sass : null,
    opName: d.base_name || null,
    insKey: d.ins_key || null,
    ctrl: d.ctrl || '',
    altMatches: d.alt_matches || [],
  };
  return {
    info,
    usedLabel,
    loHex: lo.toString(16).padStart(16, '0'),
    hiHex: hi.toString(16).padStart(16, '0'),
  };
}

export function hexEditAdopt(chunk, auto) {
  if (auto && auto.info && auto.info.schemaDecode != null) { return { ic: BigInt('0x' + auto.hiHex + auto.loHex), matched: true }; }
  const be = (chunk.candidates || []).find(c => c.label === 'big-endian int');
  return be ? { ic: be.ic, matched: false } : null;
}

export function hexPairHint(fullHex, pairSass) {
  if (!pairSass) return '';
  const lo = String(fullHex).slice(0, 16), hi = String(fullHex).slice(16, 32);
  const line = String(pairSass).trim().replace(/\s*;$/, '');
  return `As one big-endian number this word matches nothing. Read as an nvdisasm lo||hi pair it is `
    + `"${line} ;". To decode it that way, paste the pair: 0x${lo} 0x${hi}`;
}

export function hexToBigInt(hex) {
  // Interpret as LE bytes then convert to BigInt
  if (hex.length % 2) hex = '0' + hex;
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) { bytes[i] = parseInt(hex.substr(i * 2, 2), 16); }
  let n = 0n;
  for (let i = bytes.length - 1; i >= 0; i--) n = (n << 8n) | BigInt(bytes[i]);
  return n;
}

export function normalizeIcHex(raw) {
  if (raw == null) return null;
  const s = String(raw).trim().toLowerCase().replace(/0x/g, '') .replace(/[^0-9a-f]/g, '');
  if (!s.length || s.length > 32) return null;
  return s.padStart(32, '0');
}

export function xrayOrderPick(impliedOrder, autoOrder) {
  if (impliedOrder === 'nsight') return { idx: 0, note: '' };
  if (impliedOrder === 'be') return { idx: 1, note: '' };
  if (autoOrder && autoOrder.ok && autoOrder.matched && autoOrder.used_order) {
    const used = autoOrder.used_order;
    return {
      idx: used === 'nsight' ? 0 : used === 'le' ? 2 : 1,
      note: `Order-less input read as ${HD_ORDER_LABELS[used] || used} ` + '(server auto-order pick). ',
    };
  }
  return {
    idx: 1,
    note: autoOrder && autoOrder.ok ? 'Order-less input matched no variant in any byte order — read as '
        + 'one big-endian 128-bit number. ' : 'Byte-order auto-detect unavailable — read as one big-endian ' + '128-bit number. ',
  };
}

// Endpoint policies for the interactive editor and its optional evidence panels.
export function decoderRequests(request) {
  return {
    decode: body => request('/api/decode', body, 10000, 'high'),
    disasm: body => request('/api/disasm', body, 10000, 'high'),
    witness: body => request('/api/witness', body, 10000, 'low'),
    crossDecode: body => request('/api/cross_decode', body, 60000, 'low'),
  };
}
