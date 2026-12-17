"use strict";
// window.KBenchPair: two kernels timed in ONE GPU dispatch from the web UI (bench_pair, docs/SAME_BOARD_COMPARE.md
// section 8). It owns the Timing tab's "Time against…" picker and its request, the pair card's adapter (the card's
// markup is timingpane.js pairCardHtml), the "Time both in one dispatch" door of Compare with a state, and the bench
// ledger listing at the foot of the Timing tab. The card's A is always the kernel on screen: usually the pair's b, so
// Δ = A − B is the pair's own delta_pct (b against a), and when it is the pair's a every number is turned to A's view.
// Pure half: cardOf, storedCardOf, refusedCardOf, pairRequest, ledgerGroups, ledgerHtml, sideName, whereOf, onScreenOf,
// statePairSide (node: module.exports).

(function () {
  const ResultGpu = globalThis.ResultGpu || (typeof module === "object" && module.exports
    ? require("./resultgpu.js") : window.ResultGpu);
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v) => typeof v === "number" && Number.isFinite(v);
  // the SASS patch on top of the build on screen, which a pair times (0: the build itself)
  const topNow = () => (window.SassEdit && SassEdit.ktimeBlocks ? ((SassEdit.ktimeBlocks() || {}).top || 0) : 0);
  const shortId = (v) => (v ? (typeof KVName !== "undefined" && KVName.short ? KVName.short(v)
    : String(v).slice(0, 10)) : "");
  const CALLED = ["FASTER", "SLOWER", "PARITY"];
  // The ledger listing's length: a reading aid, every row is in bench_ledger {name}.
  const LEDGER_ITEMS = 12;
  // The newest rows read for the listing; a pair's partner row may be another kernel's.
  const LEDGER_READ = 400;

  // ------------------------------------------------------------------ pure half

  /** "scale@small p3", or "scale at v_abc" for a side that timed a saved state. */
  function sideName(s) {
    if (!s || typeof s !== "object") return "?";
    let out = String(s.function || "?");
    if (s.shape) out += "@" + s.shape;
    if (s.patch_id) out += " p" + s.patch_id;
    const v = s.measured_from === "look" ? s.version_id : s.at;
    if (v) out += " at " + shortId(v);
    return out;
  }
  /** "one dispatch on <board> [<uuid>], 4 ABBA rounds": where the pair ran, from the reply's gpu block. */
  function whereOf(gpu, rounds) {
    let s;
    if (typeof gpu === "string") s = "one dispatch on " + ResultGpu.name(null, gpu);
    else {
      const g = gpu || {};
      s = "one dispatch on " + (ResultGpu.name(g.gpu_type, g.device) || "the GPU") +
        (g.gpu_uuid ? " [" + g.gpu_uuid + "]" : "");
    }
    if (num(rounds) && rounds > 0) s += ", " + rounds + (rounds === 1 ? " round" : " ABBA rounds");
    return s;
  }
  // The card's letters: the side on screen is A, whichever side of the pair it is (a pair read back on its a side's
  // kernel, or a kernel against its own saved state with the working build on a).
  function letters(onScreen) {
    return onScreen === "a" ? { a: "A", b: "B" } : { a: "B", b: "A" };
  }
  // How the pair's outputs read, as a mark beside its sides (serve/run_outcome.py pair_outcome's states).
  const OUTPUT_MARKS = {
    pass: ["✓ outputs on your inputs", "tm-bp-ok", "Both sides' outputs passed their checks on your inputs. Time against runs no other input set; a compare does"],
    identical: ["✓ outputs on your inputs", "tm-bp-ok", "Both sides' outputs passed their checks on your inputs. Time against runs no other input set; a compare does"],
    fail: ["✗ outputs", "tm-bp-bad", "A side's outputs failed its checks, so its time counts nowhere"],
    differ: ["✗ outputs differ", "tm-bp-bad", "The two sides' outputs differ, so neither time counts"],
    ran: ["⚠ outputs unchecked", "tm-bp-warn", "A side had nothing to check: a time counts only when the " +
          "result behind it was checked"],
    unverified: ["⚠ outputs unverified", "tm-bp-warn", "The timed outputs could not be checked: a side's timed " +
                 "copy failed or was withheld, or nothing was read back to compare"],
    // a side's outputs could not be judged: never "passed"
    unknown: ["⚠ outputs unknown", "tm-bp-warn", "A side's outputs could not be judged, so its time counts nowhere"],
    // PAIR_VOUCH: a side's vouch kernel faulted, so the pair's outputs read "error"
    error: ["✗ outputs", "tm-bp-bad", "A side's kernel faulted at its vouch launch, so its time counts nowhere"],
    // PAIR_VOUCH: a vouch the request asked for did not complete, so the pair has no call
    vouch_not_run: ["⚠ vouch did not complete", "tm-bp-warn", "A vouch the request asked for did not complete " +
                    "(it did not run, or nothing showed it ran the timed cubin), so the pair has no call"],
    // PAIR_VOUCH: nothing checked the timed launch, and a vouch checked the same cubin at another launch
    vouched: ["✓ outputs at a check launch", "tm-bp-ok", "The timed launch had nothing to check, so a vouch " +
              "checked the same cubin at another launch in this dispatch (the note below says where)"],
  };
  // PAIR_VOUCH: the why_codes that leave some output unchecked or wrong, so no vouch mark replaces the warning
  const OUTPUT_GATES = ["pair_outputs_unchecked", "pair_outputs_not_correct", "pair_outputs_disagree",
                        "pair_vouch_not_run"];
  // PAIR_VOUCH: "vouched" only when every side either passed its own checks or only ran and a vouch checked it,
  // and no output gate holds the call; a side unverified or failed keeps its own mark. sides:
  // [{state, vouched}], each side's outcome and whether a vouch counted for it.
  function vouchMark(state, sides, whyCodes) {
    const codes = whyCodes || [];
    // a call the server held for a vouch that did not complete never wears a check mark
    if (codes.includes("pair_vouch_not_run") && ["pass", "identical", "ran"].includes(state)) return "vouch_not_run";
    // nor any call an outputs gate holds
    if (["pass", "identical"].includes(state) && codes.some((c) => OUTPUT_GATES.includes(c))) return "unknown";
    const needed = sides.filter((x) => x.state === "ran");
    const clean = sides.length > 0 && sides.every((x) => ["pass", "identical", "ran"].includes(x.state));
    return ["ran", "unverified"].includes(state) && clean && needed.length > 0 && needed.every((x) => x.vouched) &&
      !(whyCodes || []).some((c) => OUTPUT_GATES.includes(c)) ? "vouched" : state;
  }
  // The server's words name the pair's sides a and b, and the card says A and B. Server text (a reason, a caveat,
  // a warning, a refusal, a worker's error) is shown word for word, never rewritten, because no rule can tell a side
  // from a buffer named b, an article or a worker's own words. The clock and thermal caveats are
  // marks whose hover is the server's whole words (caveatsOf). When the card's letters are swapped against the
  // pair's (the pair's b on screen is A), one plain note says how to read that text, and leads those hovers too.
  const SWAP_NOTE = "In the server's words, a is this card's B and b is this card's A.";
  const swapped = (L) => L.b === "A";
  // PAIR_VOUCH: the card writes its own vouch line from the reply's structured facts (timing.vouched, vouch.mode and
  // each side's plan, shape, sizes, geometry and echo), in its own letters, so a buffer's name stays its own.
  const elems = (n) => (num(n) ? n.toLocaleString("en-US") : String(n));
  function sizeWords(sizes) {
    const xs = (sizes || []).filter((x) => Array.isArray(x) && x.length === 2);
    return xs.slice(0, 2).map(([n, c]) => (num(c) ? `${n}: ${elems(c)} elements` : String(n))).join(", ") +
      (xs.length > 2 ? ` and ${xs.length - 2} more` : "");
  }
  function placeWords(plan, shape) {
    const name = plan && plan.name;
    if (shape && (!name || name === "main")) return "shape " + shape;
    if (name && shape) return `plan ${name}, shape ${shape}`;
    return name ? "plan " + name : "its default launch";
  }
  const dimsWords = (x) => (Array.isArray(x) ? x.join("x") : typeof x === "boolean" ? (x ? "on" : "off") : String(x));
  function vouchLine(r, L) {
    const t = r.timing || {}, v = r.vouch || {};
    const same = v.mode === "same";
    const vouched = (t.vouched || []).filter((s) => v[s]);
    if (!vouched.length) return null;
    const sides = same ? ["a", "b"].filter((s) => v[s]) : vouched;
    const at = (s, plan, shape, sizes) => {
      const sz = sizeWords(sizes);
      return placeWords(plan, shape) + (sz ? ` (${sz})` : "");
    };
    const both = (f) => {
      const got = sides.map(f);
      return new Set(got).size === 1 ? got[0] : sides.map((s, i) => `${got[i]} on ${L[s]}`).join(" and ");
    };
    const vouchAt = both((s) => at(s, v[s].plan, v[s].shape, v[s].sizes));
    const timedAt = both((s) => at(s, (r[s] || {}).plan, (r[s] || {}).shape, v[s].timed_sizes));
    const who = same ? `${L.b}'s outputs were compared with ${L.a}'s`
      : sides.map((s) => L[s] + "'s").join(" and ") + " outputs were checked";
    // a worker that did not echo the bytes leaves only the hash as sent: a doubt the line keeps
    const many = sides.length > 1;
    const n = sides.reduce((t, s) => t + ((v[s].echoes || [])[0] || 0), 0);
    const m = sides.reduce((t, s) => t + ((v[s].echoes || [])[1] || 0), 0);
    const cubin = `the same cubin${many ? "s" : ""}` + (sides.some((s) => v[s].echoed === false)
      ? ` (sha256 as sent; ${n ? `the worker confirmed ${n} of ${m} items` : `the worker did not confirm ${many ? "them" : "it"}`})` : "");
    const geo = sides.flatMap((s) => Object.entries(v[s].geometry || {}).map(([k, x]) =>
      `${L[s]}'s vouch launched with ${k} ${dimsWords(x[0])} where the timed launch used ${dimsWords(x[1])}`)).join("; ");
    const tail = geo ? ` (${geo})` : "";
    if (vouchAt === timedAt)
      return `${who} at ${vouchAt} by ${cubin} in an untimed item read back whole, not in the timed items themselves${tail}`;
    return `${who} at ${vouchAt} by ${cubin}, untimed, in this dispatch, not at the timed ${timedAt}${tail}`;
  }
  // The worse of two sides' outcomes, as pair_outcome takes the worst part; a withheld row says nothing of outputs,
  // and an outcome that could not be judged is never "passed".
  const OUTCOME_RANK = ["pass", "identical", "ran", "unknown", "incomplete", "unverified", "error", "differ", "fail"];
  function worstOutcome(...states) {
    const known = states.filter((x) => OUTCOME_RANK.includes(x));
    return known.length ? known.reduce((w, x) => (OUTCOME_RANK.indexOf(x) > OUTCOME_RANK.indexOf(w) ? x : w)) : null;
  }
  function headHtml(L, a, b, outputs) {
    const chip = (side, s) => `<span class="op-vs-side ${L[side] === "A" ? "a" : "b"}" title="${esc(
      (L[side] === "A" ? "A, the kernel on screen: " : "B, the other kernel: ") + "the pair's " + side + " side, " +
      sideName(s))}"><b>${L[side]}</b> ${esc(sideName(s))}</span>`;
    const first = L.a === "A" ? ["a", a] : ["b", b], second = L.a === "A" ? ["b", b] : ["a", a];
    const m = OUTPUT_MARKS[outputs];
    const mark = m ? `<span class="tm-bp-out ${m[1]}" title="${esc(m[2] + " (outputs " + outputs + ")")}">${m[0]}</span>` : "";
    return chip(...first) + " vs " + chip(...second) + (mark ? " " + mark : "");
  }
  // A request's side names a saved state by version_id alone; a reply's side says it with measured_from.
  const reqSide = (s) => (s && s.version_id ? Object.assign({}, s, { measured_from: "look" }) : s || {});
  // Two sides of one kernel are told apart by their builds: each is named with the state it timed.
  function namedSides(a, b, ver) {
    if (!a || !b || a.function !== b.function || !ver(a) || !ver(b) || ver(a) === ver(b)) return [a || {}, b || {}];
    return [Object.assign({}, a, { at: ver(a) }), Object.assign({}, b, { at: ver(b) })];
  }
  // Words beside the card: the launch, clock and work caveats and a side on a default launch (the server's, word
  // for word), the card's own vouch line, a stored or stale card, and the swap note before any server text.
  // a side slow on launches of its own in nearly every round, so both were judged on every launch;
  // names: what the page calls side a and side b
  function ownLaunchesWords(ol, names) {
    if (!ol || (ol.side !== "a" && ol.side !== "b") || !num(ol.rounds) || !num(ol.of)) return null;
    const me = names[ol.side], other = names[ol.side === "a" ? "b" : "a"];
    return `${me} is slow on launches of its own: the fence cut them in ${ol.rounds} of ${ol.of} rounds and ` +
      `${other}'s in ${ol.other_rounds}, so both are judged on every launch` + (num(ol.cost_us)
      ? ` (${ol.cost_us < 0 ? "−" : "+"}${Math.abs(ol.cost_us).toFixed(2)} µs per launch for ${me})` : "") + ".";
  }
  function ownNote(ol, L) {
    const words = ownLaunchesWords(ol, L);
    return words ? { info: words } : null;
  }
  // the means a call judged on every launch is about, [a, b], or null
  function everyLaunchUs(ol) {
    const m = ol && ol.mean_us;
    return m && num(m.a) && num(m.b) ? [m.a, m.b] : null;
  }
  function notesOf(t, r, o) {
    const out = [], L = letters(o.onScreen);
    // the clock and thermal caveats are marks beside the overlay (caveatsOf), never a line here too
    const caveats = [t.caveat, t.work_caveat].filter((x) => typeof x === "string" && x);
    const warning = r && typeof r.warning === "string" && r.warning ? r.warning : null;
    if (swapped(L) && (caveats.length || warning || t.why)) out.push({ info: SWAP_NOTE });
    out.push(...caveats);
    const own = ownNote(t.own_launches, L);
    if (own) out.push(own);
    const line = vouchLine(r, L);             // PAIR_VOUCH: where a vouch checked a side
    if (line) out.push(line);
    if (warning) out.push(warning);
    if (o.stale) out.push(o.stale);
    return out;
  }
  // The sides' clock and thermal caveats (design §9), drawn as marks with the server's words on a slow hover
  // (powercard.js caveatsHtml); a card whose letters are swapped leads each hover with the swap note.
  function caveatsOf(t, L) {
    const got = ["clock_caveat", "thermal_caveat"].filter((k) => typeof t[k] === "string" && t[k]);
    if (!got.length) return null;
    const out = { note: swapped(L) ? SWAP_NOTE : null };
    for (const k of got) out[k] = t[k];
    return out;
  }
  // The pair's numbers say b against a. The card says A against B, so with the kernel on screen on the pair's a they
  // are turned around: the call FASTER becomes SLOWER, a delta d becomes 1/(1 + d) − 1, and the noise, a share of
  // a's time, becomes a share of b's. Each number is the server's, seen from the other side.
  const turn = (p) => (num(p) && p > -100 ? (100 / (1 + p / 100) - 100) : null);
  function fromA(onScreen, call, delta, noise, rounds, aUs, bUs) {
    const v = { call, delta, noise, rounds: rounds || [], candUs: bUs, baseUs: aUs };
    if (onScreen !== "a") return v;
    return { call: call === "FASTER" ? "SLOWER" : call === "SLOWER" ? "FASTER" : call, delta: turn(delta),
             noise: num(noise) && num(delta) && delta > -100 ? noise / (1 + delta / 100) : noise,
             rounds: v.rounds.map(turn).filter(num), candUs: aUs, baseUs: bUs, turned: true };
  }
  // Each side's power from the pair's reply (timing.power, the serve's summaries) under the card's letters, A first,
  // and the overlay of both sides that the Power & clocks drawing fetches through power_get (powercard.js).
  function powerOf(r, L) {
    const pw = (r.timing || {}).power;
    const isPh = (s) => !!(r[s] && r[s].benchmark && r[s].benchmark.phased);
    const order = L.a === "A" ? ["a", "b"] : ["b", "a"];
    const cls = (s) => (L[s] === "A" ? "tm-vs-a" : "tm-vs-b");
    const rows = pw && typeof pw === "object"
      ? order.filter((s) => pw[s] && typeof pw[s] === "object").map((s) => ({ who: L[s], cls: cls(s), p: pw[s], phased: isPh(s) }))
      : [];
    // the overlay keeps the pair's GPU, which decides whether a hover may quote a measured result for it
    const overlay = r.run_id ? { key: "pair|" + r.run_id, r: { ok: true, name: r.name, a: r.a, b: r.b,
                                                               execution: r.execution || null },
                                 sides: order.map((s) => [L[s], s, cls(s)]),
                                 rounds: Math.max(...order.map((s) => ((r[s] || {}).benchmark || {}).phased)
                                   .map((ph) => (Array.isArray(ph) ? ph.length : 1))) } : null;
    return rows.length || overlay ? { rows, overlay } : null;
  }
  // A stored pair's power as the live card has it: each side's summary from its ledger row, and the overlay's
  // handles by the pair's run id and side (a stored pair keeps its first round's payloads under power_get's side).
  function storedPowerOf(read, L) {
    const p = read.pair;
    const side = (s) => {
      const row = p[s] || {};
      const h = { op: "power_get", run_id: p.run_id, side: s, round: 0 };
      return { benchmark: typeof row.phased === "string" && row.phased && row.phased !== "off"
        ? { phased: { subject: row.phased, power_get: h } } : { power: { power_get: h } } };
    };
    const pw = {};
    for (const s of ["a", "b"]) if (p[s] && p[s].power && typeof p[s].power === "object") pw[s] = p[s].power;
    if (!Object.keys(pw).length) return null;
    return powerOf({ run_id: p.run_id, name: read.name, timing: { power: pw }, a: side("a"), b: side("b") }, L);
  }
  function cardShape(o, label, head, v, why, where, notes, whyCode, runId, power, caveats) {
    const called = CALLED.includes(v.call);
    return {
      kind: "dispatch", state: "ok", runId, label, head,
      // vs [B, A] in the across-runs card: v.b is the card's A and v.a its B, as the ledger's vs answers
      d: { vs: { call: v.call || null, why: why || (v.call ? null : "no call"),
                 delta_pct: called ? v.delta : null, noise_pct: called ? v.noise : null,
                 // why a faster side reads PARITY (its own slow launches), as the serve gave it
                 tail_charge_us: called && num(v.charge) ? v.charge : null,
                 // a phase-dithered pair is judged on its means, which resolve below the timer tick, so the
                 // card draws the means; a pair on the tick draws the medians and says why
                 basis: v.dithered ? "mean" : "median",
                 dithered: called && v.dithered ? true : null, on_the_tick: called && !v.dithered ? v.onTick || null : null,
                 // the verdict's step on the tick: a whole tick, or a fraction of one for chained or phased launches
                 quantum_us: called && !v.dithered && num(v.quantum) ? v.quantum : null,
                 // the verdict had no step to hold the call to (a chain on B200 or B300, a GPU with no tick in the
                 // catalog); a stored pair does not say, so its card says only that the step is not known
                 quantum_unknown: called && !v.dithered && !num(v.quantum) && v.quantumUnknown ? true : null,
                 // no call, no time: the two times are not comparable, so neither is drawn
                 a: { [(v.dithered ? "mean" : "median") + "_us"]: called && num(v.baseUs) ? v.baseUs : null },
                 b: { [(v.dithered ? "mean" : "median") + "_us"]: called && num(v.candUs) ? v.candUs : null } } },
      dispatch: { where, rounds: called ? v.rounds : [], whyCode, power: power || null, caveats: caveats || null,
                  // a note is a warning (text) or plain information ({info}), which takes no warning mark
                  notes: (v.turned && called ? [{ info: "This pair ran A, the kernel on screen, as its side a " +
                    "(the baseline), so its numbers are flipped to read from A." }] : []).concat(notes) },
    };
  }
  const STILL_RUNNING = (r) => "The pair is still running on the server" + (r.id ? " (" + r.id + ")" : "") +
    ": its result lands in the bench ledger below.";
  /** A bench_pair reply as pairCardHtml's input. o: {onScreen: "b" (default) | "a", stale, req}. */
  function cardOf(r, o) {
    o = o || {};
    if (!r) return null;
    if (r.ok === true && r.pending)
      return { kind: "dispatch", state: "wait", runId: null, label: "timed against another kernel in one dispatch",
               head: o.req ? headHtml(letters(o.onScreen), reqSide(o.req.a), reqSide(o.req.b), null) : "",
               waitWords: STILL_RUNNING(r), spin: false };
    if (r.ok !== true) return refusedCardOf(r, o);
    const L = letters(o.onScreen), t = r.timing || {};
    const [a, b] = namedSides(r.a, r.b, (s) => s.version_id);
    const rounds = num(t.rounds) ? t.rounds : (r.bench_rounds || {}).rounds;
    // the paired call over phase-dithered sides is their means' (timing.dithered), each side's mean_us
    const dith = t.dithered === true && num(a.mean_us) && num(b.mean_us), at = dith ? "mean_us" : "median_us";
    // a pair judged on every launch draws each side's mean over every launch, the numbers its call is about
    const [ua, ub] = everyLaunchUs(t.own_launches) || [a[at], b[at]];
    const v = Object.assign(fromA(o.onScreen, t.call, t.delta_pct, t.noise_pct,
                    Array.isArray(t.round_delta_pct) ? t.round_delta_pct.filter(num) : [], ua, ub),
                            { charge: t.tail_charge_us, dithered: dith, onTick: dith ? null : t.on_the_tick || null,
                              quantum: t.quantum_us, quantumUnknown: !!t.quantum_unknown });
    const outState = vouchMark((r.outputs || {}).state, ["a", "b"].map((s) => ({            // PAIR_VOUCH
      state: ((r[s] || {}).outcome || {}).state, vouched: (t.vouched || []).includes(s) })),
                               t.why_codes || (t.why_code ? [t.why_code] : []));
    return cardShape(o, "timed against another kernel in one dispatch", headHtml(L, a, b, outState),
                     v, t.why, whereOf(r.gpu, rounds), notesOf(t, r, o), t.why_code || null,
                     r.run_id || null, powerOf(r, L), caveatsOf(t, L));
  }
  // PAIR_VOUCH: a stored pair's vouch lines: the card's own, written from its ledger rows' structured vouch facts,
  // or, for rows written before those facts were kept, each row's stored server words as they are, with
  // server: true so the swap note goes beside them. A fact a row lacks is unknown, so the card states nothing it
  // cannot read.
  const VOUCH_FACTS = ["mode", "sizes", "timed_sizes", "echoed"];
  function storedVouchLines(p, L) {
    const sv = (s) => ((p[s] || {}).vouch && typeof p[s].vouch === "object" ? p[s].vouch : null);
    const vouched = ["a", "b"].filter((s) => sv(s) && sv(s).vouched);
    if (!vouched.length) return { lines: [], server: false };
    if (vouched.some((s) => VOUCH_FACTS.some((k) => !(k in sv(s)))))
      return { lines: [...new Set(vouched.map((s) => sv(s).words).filter(Boolean))], server: true };
    const vouch = { mode: (sv("a") || sv("b")).mode };
    for (const s of ["a", "b"]) if (sv(s)) vouch[s] = sv(s);
    const line = vouchLine({ timing: { vouched }, vouch, a: p.a, b: p.b }, L);
    return { lines: line ? [line] : [], server: false };
  }
  /** bench_ledger {pair}'s reply (a stored pair) as pairCardHtml's input. */
  function storedCardOf(read, o) {
    o = o || {};
    const p = read && read.pair;
    if (!read || read.ok !== true || !p) return refusedCardOf(read || { ok: false, error: "no reply" }, o);
    const L = letters(o.onScreen);
    const [a, b] = namedSides(p.a, p.b, (s) => s.version);
    // both rows phase-dithered: the means, as the live card draws them
    const dith = a.dithered === true && b.dithered === true && num(a.mean_us) && num(b.mean_us);
    const at = dith ? "mean_us" : "median_us";
    const [ua, ub] = everyLaunchUs(p.own_launches) || [a[at], b[at]];
    const v = Object.assign(fromA(o.onScreen, p.call, p.delta_pct, p.noise_pct, [], ua, ub),
                            { charge: p.tail_charge_us, dithered: dith,
                              onTick: dith ? null : a.on_the_tick || b.on_the_tick || null, quantum: p.quantum_us });
    // The mark is decided as the live card decides it, from the server's own states and gates: the pair's
    // outputs state (rows written before the ledger kept it: the worse of the rows), each side's state, and
    // whether a vouch counted for it (PAIR_VOUCH)
    const stored = vouchMark(p.outputs || worstOutcome(a.outcome, b.outcome),
                             [p.a, p.b].filter(Boolean).map((s) => ({
                               state: s.outcome, vouched: Boolean((s.vouch || {}).vouched) })),
                             p.why_codes || (p.why_code ? [p.why_code] : []));
    const why = p.timing_withheld || p.why, vl = storedVouchLines(p, L);
    return cardShape(o, "a stored pair, timed in one dispatch", headHtml(L, a, b, stored),
                     v, why, whereOf(p.gpu), [{ info: `stored pair, run ${String(p.run_id || "")
                       .slice(0, 11)}` }].concat(swapped(L) && (why || vl.server)
                       ? [{ info: SWAP_NOTE }] : [], ownNote(p.own_launches, L) || [], vl.lines,
                       o.stale ? [o.stale] : []),
                     p.why_code || null, p.run_id || null, storedPowerOf(read, L));
  }
  /** A refused pair (ok: false): its reason and hint in words, no time; the sides only when a request named them. */
  function refusedCardOf(r, o) {
    o = o || {};
    const req = o.req;
    const L = letters(o.onScreen);
    const words = String((r && r.error) || "the server did not answer");
    const hint = r && r.hint && !words.includes(String(r.hint)) ? " " + r.hint : "";
    return { kind: "dispatch", state: "refused", runId: null,
             label: "timed against another kernel in one dispatch",
             head: req ? headHtml(L, reqSide(req.a), reqSide(req.b), null) : "",
             code: (r && r.code) || null,
             why: (req ? "Not timed: " : "Not read: ") + words + (/[.!?]$/.test(words) ? "" : ".") + hint,
             // a refused pair's words say a and b; the card's letters may be the other way round (a refused
             // read of a stored pair names no side)
             sideNote: req && swapped(L) && r && r.error ? SWAP_NOTE : null };
  }
  /** The card while a pair is out: the two sides it times, and that it runs. */
  function busyCardOf(req, o) {
    return { startedAt: o?.startedAt, kind: "dispatch", state: "wait",
             label: "timed against another kernel in one dispatch",
             head: headHtml(letters((o || {}).onScreen), reqSide((req || {}).a), reqSide((req || {}).b), null),
             waitWords: "Timing both kernels in one GPU dispatch, in alternating ABBA rounds…", running: true };
  }
  /** The request "Time against…" sends: the pick as a, the kernel on screen as b. pick: {name, fn, other ("fn:<f>" or
   *  "v:<state>"), bPlanName, bShape, aPlanName, aShape, same}; env: {top, bench, gpu, gpuHeld, cancelId}. The patch
   *  stack is the artifact's, so it rides on every side that is a function of the working copy, never on a state. */
  function pairRequest(pick, env) {
    env = env || {};
    const v = pick.other || "";
    const a = v.startsWith("fn:") ? { function: v.slice(3) } : { function: pick.fn, version_id: v.slice(2) };
    if (!a.version_id && env.top > 0) a.patch_id = env.top;
    if (pick.bPlanName && pick.bPlanName !== "main") a.plan = pick.bPlanName;
    if (pick.bShape) a.shape = pick.bShape;
    // b is the working copy, or a saved state when the pick names one (a go's time against a version pins both sides,
    // so another client's build of this kernel is never the one measured); a saved state is patched already
    const b = pick.bVersion ? { function: pick.fn, version_id: pick.bVersion } : { function: pick.fn };
    if (!b.version_id && env.top > 0) b.patch_id = env.top;
    if (pick.aPlanName && pick.aPlanName !== "main") b.plan = pick.aPlanName;
    if (pick.aShape) b.shape = pick.aShape;
    const req = { name: pick.name, a, b, bench: env.bench == null ? true : env.bench };
    if (env.phasedTiming !== undefined) req.phased_timing = env.phasedTiming;
    if (pick.same) req.outputs = "same";
    // as a run asks: a GPU the plan pins is the plan's, else the run's GPU type
    if (env.gpu && !env.gpuHeld) req.gpu_type = env.gpu;
    if (env.cancelId) req.cancel_id = env.cancelId;
    return req;
  }

  /** The listing's items, newest first: a single row, or a pair's two rows {kind: "pair", id, a, b}. Rows of `fn`,
   *  and each pair that has a row of `fn` with both its rows. */
  function ledgerGroups(entries, fn, max) {
    const rows = (Array.isArray(entries) ? entries : []).filter((e) => e && typeof e === "object");
    const pairs = new Set(rows.filter((e) => e.mode === "pair" && e.pair_id && e.function === fn)
      .map((e) => e.pair_id));
    const out = [], seen = new Map(), cap = max || LEDGER_ITEMS;
    // past the cap only the partners of pairs already listed are read, so no listed pair lacks a row
    for (let i = rows.length - 1; i >= 0; i--) {
      const e = rows[i], full = out.length >= cap;
      if (e.mode === "pair" && e.pair_id && pairs.has(e.pair_id)) {
        let g = seen.get(e.pair_id);
        if (!g && full) continue;
        if (!g) { g = { kind: "pair", id: e.pair_id, a: null, b: null }; seen.set(e.pair_id, g); out.push(g); }
        if (e.pair_side === "a" || e.pair_side === "b") g[e.pair_side] = e;
      } else if (!full && e.function === fn && e.mode !== "pair") out.push({ kind: "row", e });
    }
    return out;
  }
  // a ledger row's key: its run, and a Compare's side, whose two rows share the run
  const ledgerKey = (e) => String(e.run_id) + (e.mode === "compare" ? "|" + (e.side || "") : "");
  const medUs = (e) => num(e.median_us) ? e.median_us : num(e.median_ms) ? e.median_ms * 1000 : null;
  function gpuCell(e) {
    const name = (ResultGpu.name(e.gpu_type, e.device_name) || "");
    const u = String(e.gpu_uuid || "").replace(/^GPU-/, "").slice(0, 8);
    return `<td class="tm-led-gpu" title="${esc(name + (u ? " [" + u + "]" : "") || "no GPU recorded")}">` +
      `${esc(name || "—")}${u ? ` <span class="tm-dim">[${esc(u)}]</span>` : ""}</td>`;
  }
  // the page's one stamp (fmt.js): "15:42" today, "10-30 15:42" this year, the full stamp on the hover; `shown`: the
  // run on the Kernel time card, dotted as a result tab's picker dots the result on screen
  function whenCell(e, shown) {
    const fmt = typeof fmtWhenShort === "function" && num(e.t);
    return `<td class="tm-led-when" title="${esc(fmt ? fmtWhenFull(e.t) : "")}">${shown ? "● " : ""}` +
      `${esc(fmt && fmtWhenShort(e.t) || "—")}</td>`;
  }
  function timeCell(e, fmtUs, noCall) {
    const held = e.outcome === "timing_withheld" || typeof e.timing_withheld === "string";
    if (held) return `<td class="tm-led-us tm-dim" title="${esc(e.timing_withheld || "timing withheld")}">withheld</td>`;
    // a pair with no call: its two times are not comparable, so neither is shown (the raw rows keep them)
    if (noCall) return `<td class="tm-led-us tm-dim" title="${esc("No call: " + noCall)}">—</td>`;
    const us = medUs(e);
    return `<td class="tm-led-us">${us == null ? "—" : esc(fmtUs(us))}${phasedMark(e)}</td>`;
  }
  // A phased row's time per launch is back to back with the L2 carried over, never comparable with an unphased one:
  // a mark beside it, whose slow hover names the phases it ran (the row's subject, timing_verdict.phased_subject).
  function phasedMark(e) {
    const ph = typeof e.phased === "string" && e.phased && e.phased !== "off" ? e.phased : null;
    if (!ph) return "";
    const set = ph.replace(/^phased\s*/, "");
    const words = set ? set.split(",").map((kv) => kv.replace(/_ms=/, " ").trim() + " ms").join(", ") : "";
    return ` <span class="tm-led-ph" title="${esc("Phased: the median of its intervals' time per launch, back to back " +
      "with the L2 carried over, so it is not comparable with an unphased time" + (words ? ". Phases: " + words : "") +
      ".")}" data-tip="help" aria-label="phased">φ</span>`;
  }
  // `at`: the state the row timed, when its pair's other row is the same kernel (or it measured a saved state)
  function kernelCell(e, fn, at) {
    const s = { function: e.function, shape: e.shape, patch_id: e.patch_id,
                at: at || (e.measured_from === "look" ? e.version_id : null) };
    // the server's timing_verdict.row_counts: a time counts when its outcome is pass, identical or ran
    const bad = e.outcome && !["pass", "identical", "ran", "timing_withheld"].includes(e.outcome);
    // a compare's reference side (serve/ledger_ops.py:_is_ref_entry) is the kernel's reference, not the kernel
    const ref = e.side === "ref" || !!e.ref_version_id;
    return `<td class="tm-led-fn${e.function === fn && !ref ? " tm-led-here" : ""}" title="${esc(
      (ref ? "the reference of " + (e.function === fn ? "the kernel on screen" : "another kernel")
        : e.function === fn ? "the kernel on screen" : "another kernel") +
      (ref && e.ref_version_id ? ", version " + e.ref_version_id : e.version_id ? ", build " + e.version_id : "") +
      (e.outcome ? ", outputs " + e.outcome : ""))}">${esc(ref ? "the reference" : sideName(s))}` +
      (bad ? ` <span class="tm-bp-warn" title="${esc("outputs " + e.outcome + ": this time counts nowhere")}">⚠</span>` : "") +
      `</td>`;
  }
  // The pair's call on b's row: this row against the pair's other row.
  function callCell(b, a) {
    const call = b && b.pair_call;
    const vs = sideName({ function: (a || {}).function, shape: (a || {}).shape, patch_id: (a || {}).patch_id,
                          at: (a || {}).function === (b || {}).function ? (a || {}).version_id : null });
    if (!CALLED.includes(call)) {
      const why = (b && (b.pair_why || b.timing_withheld)) || "no call";
      return `<td class="tm-led-call tm-same" title="${esc("No call against " + vs + ": " + why)}">≠ no call</td>`;
    }
    const p = b.pair_delta_pct, n = b.pair_noise_pct;
    const tip = `This row against ${vs}, timed in one dispatch: ${call}` + (num(p) ? ` ${p >= 0 ? "+" : "−"}${
      Math.abs(p).toFixed(1)} %` : "") + (num(n) ? ` (noise ${n.toFixed(1)} %)` : "") +
      (num(b.pair_tail_charge_us) ? `, faster only without its own slow launches (+${
        b.pair_tail_charge_us.toFixed(2)} µs per launch)` : "");
    if (call === "PARITY" || !num(p))
      return `<td class="tm-led-call tm-same" title="${esc(tip)}">≈ same</td>`;
    const faster = call === "FASTER";
    return `<td class="tm-led-call ${faster ? "tm-better" : "tm-worse"}" title="${esc(tip)}">${faster ? "▼" : "▲"} ` +
      `${esc(Math.abs(p).toFixed(1))} %</td>`;
  }
  function ledgerGraph(groups, fn) {
    // a compare's reference row (kernelCell) times the reference, not this kernel, so the line leaves it out
    const rows = groups.flatMap(g => g.kind === "row" ? [g.e] : [g.a, g.b]).filter(e => e && e.function === fn &&
      e.side !== "ref" && !e.ref_version_id &&
      !e.timing_withheld && (!e.outcome || ["pass", "identical", "ran"].includes(e.outcome)) && medUs(e) > 0).reverse();
    // Connect only the newest run's measurement conditions; other conditions remain in the table.
    const frame = e => JSON.stringify([e.gpu_uuid || e.device_name || e.gpu_type, e.l2, e.l2_start, e.l2_mode, e.phased, e.shape, e.grid, e.block]);
    const last = rows[rows.length - 1];
    const pts = last ? rows.filter(e => frame(e) === frame(last)) : [];
    if (pts.length < 2) return "";
    const lo = Math.min(...pts.map(medUs)), hi = Math.max(...pts.map(medUs));
    const x = i => 4 + i * 592 / (pts.length - 1), y = e => 42 - (medUs(e) - lo) / (hi - lo || 1) * 34;
    return `<svg class="tm-ledger-graph" viewBox="0 0 600 48" role="img" aria-label="Recent comparable kernel times, oldest to newest">` +
      `<polyline points="${pts.map((e,i) => x(i)+","+y(e)).join(" ")}"/>` + pts.map((e,i) =>
        `<circle cx="${x(i)}" cy="${y(e)}" r="3"><title>${esc(String(medUs(e)))} µs</title></circle>`).join("") +
      `</svg><div class="tm-axis"><span>Oldest</span><span>Newest · ${esc(String(medUs(last)))} µs</span></div>`;
  }
  /** The listing's table; fmtUs is the Execution pane's. */
  function ledgerHtml(groups, fn, fmtUs, o) {
    o = o || {};
    if (!groups) return "";
    const n = groups.length;
    const body = groups.map((g) => {
      if (g.kind === "row") {
        const e = g.e, shown = !!(o.shown && o.shown(e));
        const mode = e.mode === "compare" ? (e.role || "compare") : "run";
        // a row the Kernel time card can show (SassEdit.ledgerTimed), of this build or another, which names its version
        const show = !shown && o.showable && o.showable(e) ? ` <button type="button" class="tm-link tm-led-show" ` +
          `data-led-show="${esc(ledgerKey(e))}" title="Show this run's time on the Kernel time card above">show</button>` : "";
        return `<tbody class="tm-led-one"><tr${shown ? ` class="tm-led-shown"` : ""}>${whenCell(e, shown)}` +
          `<td class="tm-led-kind" title="${esc(e.mode === "compare" ? "one side of a same-dispatch compare"
            : "a single timed run")}">${esc(mode)}${show}</td>` +
          kernelCell(e, fn, o.at && o.at(e)) + timeCell(e, fmtUs) + gpuCell(e) + `<td class="tm-led-call"></td></tr></tbody>`;
      }
      const a = g.a || {}, b = g.b || {};
      const open = `<button type="button" class="tm-link tm-led-open" data-bp-open="${esc(g.id)}" title="${esc(
        "Show this pair's call and both sides on the card above (run " + g.id + ")")}">open</button>`;
      const noCall = CALLED.includes(b.pair_call) ? null : b.pair_why || b.timing_withheld || "no call";
      const [na, nb] = namedSides(a, b, (x) => x.version_id);
      const rowOf = (e, side, first) => `<tr class="tm-led-${side}">` + whenCell(e) +
        (first ? `<td class="tm-led-kind" rowspan="2" title="${esc("Two kernels timed in one dispatch, run " + g.id +
          ": the call is on the b row, against the a row")}"><span class="tm-led-pair">pair</span> ${open}</td>` : "") +
        kernelCell(e, fn, (side === "a" ? na : nb).at) + timeCell(e, fmtUs, noCall) + gpuCell(e) +
        (side === "b" ? callCell(b, a) : `<td class="tm-led-call"></td>`) + `</tr>`;
      return `<tbody class="tm-led-pairgrp" data-pair="${esc(g.id)}">` + rowOf(a, "a", true) + rowOf(b, "b", false) +
        `</tbody>`;
    }).join("");
    return `<details class="tm-card tm-ledger"${o.open ? " open" : ""}><summary><b>Bench ledger</b> ` +
      // fewer rows than the ledger may show, of a read that was not cut, are all of them: "the newest" only else, and
      // "of N" when the read holds more (`total`), which the Show N runs box below lists
      `<span class="tm-sub">${n ? `${n < (o.count || LEDGER_ITEMS) && o.all !== false ? "" : "the newest "}${n}` +
        (o.total > n ? ` of ${o.total}${o.all === false ? "+" : ""}` : "") +
        ` timed ${n === 1 && !(o.total > n) ? "run" : "runs"} of this kernel` : "no timed run of this kernel yet"}</span></summary>` +
      (o.error ? `<div class="se-note op-vs-none">${esc(o.error)}</div>` : "") +
      `<label class="tm-ledger-count">Show <input type="number" min="2" max="200" step="1" data-ledger-count value="${o.count || LEDGER_ITEMS}" aria-label="Timing history runs shown"> runs</label>` +
      ledgerGraph(groups, fn) +
      (n ? `<table class="tm-ledtab"><thead><tr><th>when</th><th>kind</th><th>kernel</th>` +
        `<th class="tm-led-us">median</th><th>GPU</th><th title="The pair's call, on its b row">call</th></tr></thead>` +
        body + `</table>` : "") + `</details>`;
  }

  /** The side of a stored pair (bench_ledger {pair}) the kernel on screen is: the side of `fn`, and of two such
   *  sides the one at the working build `workVid` (a kernel timed against its own saved state). */
  function onScreenOf(pair, fn, workVid) {
    const a = (pair || {}).a || {}, b = (pair || {}).b || {};
    if (a.function === fn && b.function !== fn) return "a";
    if (a.function === fn && b.function === fn && workVid && a.version === workVid && b.version !== workVid) return "a";
    return "b";
  }
  /** A stored pair that timed state `bVid` against build `aVid`, both of kernel `fn` -> the side on screen (the one
   *  at `aVid`), else null. An unknown `aVid` matches nothing: a pair is never guessed to be this compare's. */
  function statePairSide(pair, fn, bVid, aVid) {
    const a = (pair || {}).a || {}, b = (pair || {}).b || {};
    if (!fn || !bVid || !aVid || bVid === aVid || a.function !== fn || b.function !== fn) return null;
    if (a.version === bVid && b.version === aVid) return "b";
    if (b.version === bVid && a.version === aVid) return "a";
    return null;
  }

  const PURE = { sideName, onScreenOf, statePairSide, whereOf, cardOf, storedCardOf, refusedCardOf, busyCardOf,
                 worstOutcome, pairRequest, ledgerGroups, ledgerHtml, LEDGER_ITEMS, CALLED,
                 everyLaunchUs, ownLaunchesWords };
  if (typeof module === "object" && module.exports) module.exports = PURE;
  if (typeof document === "undefined" || typeof window === "undefined") return;

  // ------------------------------------------------------------------ the page

  // key -> {id, req, reply, stored, busy, onScreen, epoch}: "fn|<name>|<fn>" for Time against…, "state|…" for a state
  const RESULTS = new Map();
  // a new slot, with its own number: a new pair is a new card (its fold, its status line)
  let SLOT_SEQ = 0;
  const slotOf = (o) => Object.assign({ id: ++SLOT_SEQ }, o);
  let INFLIGHT = null;            // the one pair out: {key}
  const EVENTS = Panes.latest();  // each "open" and each landed pair: the newest is the card
  let POP = null;                 // the open picker
  // held: the name whose read the verify upgrade held (Panes.benchLedger), read again on kscope:ledger-ready
  const LEDGER = { key: "", groups: null, error: null, gen: 0, open: null, entries: null, held: null };
  // what a stored pair's card says while its read waits for the kernel's verify upgrade
  const HELD_WORDS = "Reading the stored pair once this kernel's verify upgrade lands…";
  const LEDGER_HELD_WORDS = "The bench ledger is read once this kernel's verify upgrade lands. If it never does, " +
    "build the kernel again.";

  const $ = (id) => document.getElementById(id);
  const looking = () => !!(window.KSubject && KSubject.looking && KSubject.looking());
  const fnNow = () => (($("func") || {}).value) || ((window.KSubject && KSubject.current && KSubject.current()) || {}).func || "";
  function nameNow() {
    const s = window.SassEdit && SassEdit.subject ? SassEdit.subject() : null;
    if (s && s.name) return s.name;
    const c = window.KSubject && KSubject.current ? KSubject.current() : null;
    return c && c.file ? String(c.file).replace(/\.json$/, "") : "";
  }
  const epochNow = () => (window.AppLive && AppLive.workingArtifactEpoch ? AppLive.workingArtifactEpoch() : null);
  const fmtUs = (us) => (window.OutputPane && OutputPane.fmtUs ? OutputPane.fmtUs(us) : us.toFixed(2) + " µs");
  const repaint = () => { if (window.TimingPane && TimingPane.paintTiming) TimingPane.paintTiming(); };
  const label = (fn) => (window.FnNames && FnNames.label ? FnNames.label(String(fn)) : String(fn));

  function otherKernels(fn) {
    const sel = $("func");
    const all = sel ? [...sel.options].map((o) => o.value).filter(Boolean) : [];
    return [...new Set(all)].filter((f) => f !== fn);
  }
  function savedStates() {
    const P = window.KPair;
    const all = P && P.states ? P.states() : [];
    const w = window.AppLive && AppLive.workingVersion ? AppLive.workingVersion() : null;
    const ref = pinnedRef();
    return all.filter((v) => v && v.id && v.id !== w && !(ref && v.id === ref.version_id));
  }
  // the kernel's pinned reference (refcompare.js), timed as a saved state of it
  function pinnedRef() {
    const R = typeof window !== "undefined" ? window.RefCompare : null;
    return R && R.pinnedRef ? R.pinnedRef() : null;
  }
  /** Why a pair cannot be timed now, in words ("" when it can). */
  /** Why no pair can be dispatched now, in words ("" when one can): the gates a timed run has, and one pair at a
   *  time. Time against… and Compare with a state's "Time both in one dispatch" share them. */
  function doorWhy() {
    if (looking()) return "your working copy on screen: a look measures only the looked state (Measure this state)";
    if (INFLIGHT) return "the pair in flight to finish";
    const name = nameNow(), fn = fnNow();
    if (!name || !fn) return "a kernel picked in the viewer";
    const LP = window.LaunchPanel;
    const busy = (LP && LP.isBusy && LP.isBusy()) || (window.SassEdit && SassEdit.isBusy && SassEdit.isBusy());
    if (busy) return "the run in flight to finish";
    const gpu = LP && LP.gpuRefusal ? LP.gpuRefusal() : "";
    if (gpu) return gpu;
    const why = LP && LP.blocked ? LP.blocked("time") : "";
    return why ? String(why) : "";
  }
  /** Why "Time against…" is shut, in words ("" when it is open). */
  function blockedWhy() {
    const why = doorWhy();
    if (why) return why;
    const fn = fnNow();
    if (!otherKernels(fn).length && !savedStates().length && !pinnedRef())
      return "another kernel in this file, its reference, or a saved state of it, to time against";
    return "";
  }
  // A cpu-only server times nothing: no "Time against…", and no one-dispatch door (outputpane_profile.js offerPair).
  const cpuOnly = () => typeof window !== "undefined" && !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  function controlHtml() {
    if (cpuOnly()) return "";
    const why = blockedWhy();
    return `<button type="button" class="tm-against" id="opTimeAgainst" aria-haspopup="dialog" ` +
      `aria-expanded="${POP ? "true" : "false"}"${why ? " disabled" : ""} title="${esc(why
        ? /* not a wait: an abbreviated value or static text. */ "Time against… needs " + why
        : "Time the kernel on screen against another kernel, its reference, or itself at a saved state, in one " +
          "GPU dispatch: the two take turns in ABBA rounds on one board, so the call is never across two boards")}">` +
       `Time against${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>`;
  }

  // ----- the picker

  async function planOf(name, fn, planName) {
    const body = { name, function: fn };
    if (planName && planName !== "main") body.plan_name = planName;
    const t = await Panes.httpPost("api/plan", body);
    return t && t.json && t.json.ok !== false ? t.json : null;
  }
  const shapesOf = (plan) => (((plan || {}).summary || {}).shapes || []).filter((s) => typeof s === "string");
  const plansOf = (plan) => (((plan || {}).plans) || []).map((p) => p && p.name).filter(Boolean);
  function optionsHtml(fn) {
    const k = otherKernels(fn), s = savedStates(), ref = pinnedRef();
    return (ref ? `<optgroup label="the reference"><option value="v:${esc(ref.version_id)}">` +
        `${esc(ref.face)}</option></optgroup>` : "") +
      (k.length ? `<optgroup label="another kernel of this file">` + k.map((f) =>
      `<option value="fn:${esc(f)}">${esc(label(f))}</option>`).join("") + `</optgroup>` : "") +
      (s.length ? `<optgroup label="${esc(label(fn))} at a saved state">` + s.map((v) =>
        `<option value="v:${esc(v.id)}">${esc(stateLabel(v))}</option>`).join("") + `</optgroup>` : "");
  }
  /** A saved state as a picker lists it: its short id, when it was saved in the reader's clock (as Compare's picker
   *  of the same states shows it), and its label. Plain text. The Sweep tab's picker uses it too. */
  function stateLabel(v) {
    const when = v.created_at ? (typeof fmtWhenShort === "function" && fmtWhenShort(v.created_at)) ||
      String(v.created_at).slice(5, 16).replace("T", " ") : "";
    return [shortId(v.id), when, v.label].filter(Boolean).join(" · ");
  }
  const selHtml = (bp, items, cur, dflt) => `<select data-bp="${bp}">` +
    (dflt ? `<option value="">${esc(dflt)}</option>` : "") +
    items.map((x) => `<option value="${esc(x)}"${x === cur ? " selected" : ""}>${esc(x)}</option>`).join("") + `</select>`;
  function popHtml(st) {
    const fn = st.fn;
    const aPlan = st.aPlan, bPlan = st.bPlan;
    const bShapes = shapesOf(bPlan), aShapes = shapesOf(aPlan), bPlans = plansOf(bPlan);
    return `<div class="bp-head">Time <b>${esc(label(fn))}</b> against another kernel, its reference or a saved ` +
      `state in one GPU dispatch. ` +
      `The card calls the kernel on screen <b>A</b> and the one you pick <b>B</b>.</div>` +
      `<label class="bp-row"><span class="bp-k"><b class="tm-vs-b">B</b> time against</span>` +
      `<select data-bp="other">${optionsHtml(fn)}</select></label>` +
      (bPlans.length > 1 ? `<label class="bp-row"><span class="bp-k">B's plan</span>` +
        selHtml("bplan", bPlans, st.bPlanName || "main") + `</label>` : "") +
      `<label class="bp-row"><span class="bp-k">B's shape</span>` + (bShapes.length
        ? selHtml("bshape", bShapes, st.bShape, "the plan's own launch") : `<span class="bp-v">${bPlan ? "the plan's own launch (it names no shapes)" : st.loading ? KElapsed.wait("reading its plan…", st.startedAt) : "its plan's own launch"}</span>`) +
      `</label>` +
      `<div class="bp-row"><span class="bp-k"><b class="tm-vs-a">A</b> on screen</span><span class="bp-v">${esc(label(fn))}` +
      `${st.top ? " p" + st.top : ""}, ${esc("plan " + (st.aPlanName || "main"))}</span></div>` +
      `<label class="bp-row"><span class="bp-k">A's shape</span>` + (aShapes.length
        ? selHtml("ashape", aShapes, st.aShape, "the plan's own launch") : `<span class="bp-v">the plan's own launch</span>`) +
      `</label>` +
      `<label class="bp-check" title="Judge A's outputs against B's in the same dispatch (outputs: same). Without it each ` +
      `side is judged by its own plan's checks, and a side with nothing to check makes no call."><input type="checkbox" ` +
      `data-bp="same"${st.same ? " checked" : ""}> A's outputs must equal B's</label>` +
      `<div class="bp-note">Both run on ${esc(st.gpu || "the server's GPU")}, in one dispatch, with the Timing tab's Perf ` +
      `settings.</div>` +
      `<div class="bp-acts"><button type="button" class="se-btn bp-go" data-bp="go">Time both in one dispatch</button>` +
      `<button type="button" class="se-btn bp-cancel" data-bp="close">Cancel</button></div>`;
  }
  let PICK = null;                // the picker's state
  function closePicker(refocus) {
    const had = POP && POP.contains(document.activeElement);
    if (POP) POP.remove();
    POP = null; PICK = null;
    const btn = $("opTimeAgainst");
    if (btn) { btn.setAttribute("aria-expanded", "false"); if (refocus && had) btn.focus(); }
  }
  function placePicker(anchor) {
    if (!POP || !anchor) return;
    if (window.Panes && Panes.placePop) { Panes.placePop(anchor, POP, { align: "start" }); return; }
    const r = anchor.getBoundingClientRect();
    POP.style.left = Math.max(8, Math.min(r.left, window.innerWidth - POP.offsetWidth - 8)) + "px";
    POP.style.top = (r.bottom + 4) + "px";
  }
  function paintPicker() {
    if (!POP || !PICK) return;
    const focus = document.activeElement && POP.contains(document.activeElement) ? document.activeElement.dataset.bp : null;
    const other = POP.querySelector("[data-bp=other]");
    if (other) PICK.other = other.value;
    POP.innerHTML = popHtml(PICK);
    const sel = POP.querySelector("[data-bp=other]");
    if (sel && PICK.other) sel.value = PICK.other;
    const go = POP.querySelector("[data-bp=go]");
    if (go) go.disabled = !!PICK.loading || !(sel && sel.value);
    const f = focus && POP.querySelector(`[data-bp="${focus}"]`);
    if (f) f.focus();
  }
  async function loadOther() {
    if (!PICK) return;
    const st = PICK, v = st.other || "";
    const fn = v.startsWith("fn:") ? v.slice(3) : st.fn;
    // a later pick's read wins: an older reply landing last must not shape the newer pick
    const seq = st.seq = (st.seq || 0) + 1;
    st.startedAt = performance.now(); st.loading = true; st.bPlan = null; paintPicker();
    const plan = await planOf(st.name, fn, st.bPlanName);
    if (PICK !== st || st.seq !== seq) return;
    st.loading = false; st.bPlan = plan;
    const shapes = shapesOf(plan);
    if (!shapes.includes(st.bShape)) st.bShape = "";
    // B's shape picks A's too while A's plan has it, until A's is picked by hand
    if (!st.aShapeSet) st.aShape = shapesOf(st.aPlan).includes(st.bShape) ? st.bShape : "";
    paintPicker();
  }
  function openPicker(anchor) {
    if (POP) { closePicker(true); return; }
    const why = blockedWhy();
    if (why || !anchor) return;
    const LP = window.LaunchPanel;
    const aPlan = LP && LP.plan ? LP.plan() : null;
    const top = topNow();
    const gpu = runGpuType();
    PICK = { name: nameNow(), fn: fnNow(), aPlan, aPlanName: (aPlan && aPlan.plan_name) || "main",
             aShape: ((aPlan || {}).summary || {}).shape_name || "", top, gpu, same: false, bShape: "",
             bPlanName: "main", loading: false };
    POP = document.createElement("div");
    POP.id = "tmAgainstPop";
    POP.className = "bp-pop";
    POP.setAttribute("role", "dialog");
    POP.setAttribute("aria-label", "Time against another kernel");
    document.body.appendChild(POP);
    paintPicker();
    PICK.other = (POP.querySelector("[data-bp=other]") || {}).value || "";
    anchor.setAttribute("aria-expanded", "true");
    placePicker(anchor);
    const first = POP.querySelector("[data-bp=other]");
    if (first) first.focus();
    loadOther();
    POP.addEventListener("change", (e) => {
      const k = e.target && e.target.dataset ? e.target.dataset.bp : null;
      if (!PICK || !k) return;
      if (k === "other") { PICK.other = e.target.value; PICK.bPlanName = "main"; loadOther(); }
      else if (k === "bplan") { PICK.bPlanName = e.target.value; loadOther(); }
      else if (k === "bshape") {
        PICK.bShape = e.target.value;
        if (!PICK.aShapeSet) PICK.aShape = shapesOf(PICK.aPlan).includes(PICK.bShape) ? PICK.bShape : "";
        paintPicker();
      } else if (k === "ashape") { PICK.aShape = e.target.value; PICK.aShapeSet = true; }
      else if (k === "same") PICK.same = !!e.target.checked;
    });
    POP.addEventListener("click", (e) => {
      const b = e.target && e.target.closest ? e.target.closest("button[data-bp]") : null;
      if (!b || b.disabled) return;
      if (b.dataset.bp === "close") closePicker(true);
      else if (b.dataset.bp === "go") { const st = PICK; closePicker(true); timeAgainstOnScreen(st); }
    });
    POP.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closePicker(true); }
    });
    // the picker sits at the page's end, so Tab walks it as if it sat right after Time against, and leaving it closes it
    if (window.KChrome && KChrome.menuKeys) KChrome.menuKeys(POP, () => $("opTimeAgainst"), () => closePicker(false));
  }
  document.addEventListener("mousedown", (e) => {
    if (POP && !(e.target && e.target.closest && (e.target.closest("#tmAgainstPop") || e.target.closest("#opTimeAgainst"))))
      closePicker(false);
  });
  document.addEventListener("kscope:subject", () => closePicker(false));

  // ----- the request and its result

  function runGpuType() {
    if (window.SassEdit && SassEdit.runGpuType) return SassEdit.runGpuType() || null;
    return null;
  }
  // The pair's one bench: the plans' own (bench: true, the serve refuses two that differ), as a Time press would send
  // it (LaunchRules.paramsFor), and the phased-timing choice that rides beside it (undefined: none). `other`: the
  // other side's plan, when known.
  function timedNow(other) {
    const LP = window.LaunchPanel;
    if (!(LP && LP.paramsFor)) return { bench: true };
    let p;
    try { p = LP.paramsFor("run", { timed: true, plan: LP.plan ? LP.plan() : null }); }
    catch (e) { return { bench: true }; }
    const phased = LP.phasedOn ? LP.phasedOn(p.phased_timing) : false;
    const obj = p.bench && typeof p.bench === "object";
    // The serve takes a raw-readings request only inside a bench object, and a display card must never change what
    // is timed: the pair sends the computed bench only when the other side's plan computes the same one, so the serve
    // times exactly what bench: true would; otherwise today's request, and the card says no readings were kept.
    const asks = obj && !phased && p.bench.power === "raw";
    let raw = false;
    if (asks && other) {
      let q = null;
      try { q = LP.paramsFor("run", { timed: true, plan: other }); } catch (e) { q = null; }
      raw = !!(q && q.bench && JSON.stringify(q.bench) === JSON.stringify(p.bench));
    }
    const bench = raw ? p.bench : true;
    return { bench, phased_timing: p.phased_timing };
  }
  // The plan on screen pins its GPU type: then, as a run does (sassedit.js runCompare), the request names none.
  function gpuHeld() {
    const LP = window.LaunchPanel, plan = LP && LP.plan ? LP.plan() : null;
    return !!(plan && plan.resolved && plan.resolved.gpu_type);
  }
  const newCancelId = () => (window.LaunchPanel && LaunchPanel.newCancelId ? LaunchPanel.newCancelId()
    : "bp_" + Date.now().toString(36) + Math.random().toString(36).slice(2, 10));
  function requestFrom(st) {
    // B's plan, once the picker has read it (A's is the plan on screen)
    const t = timedNow(st.loading ? null : st.bPlan || null);
    return pairRequest(st, { top: st.top, bench: t.bench, phasedTiming: t.phased_timing, gpu: st.gpu,
                             gpuHeld: gpuHeld(), cancelId: newCancelId() });
  }
  const keyFn = (name, fn) => "fn|" + name + "|" + fn;
  const keyState = (name, fn, vid, rid) => "state|" + name + "|" + fn + "|" + vid + "|" + (rid || "");
  function timeAgainst(st) {
    if (!st) return null;
    return dispatch(keyFn(st.name, st.fn), requestFrom(st), st.fn);
  }
  // The build on screen first, for a pair whose b side it is, as a GPU press builds first (LaunchPanel.ensureBuilt).
  // -> true when the build is whole (and the pair goes on with what it reads afterwards), false when the pair was not
  // timed, which the verdict line says.
  const kernelNow = () => String(nameNow() || "").replace(/_live$/, "");   // the same across a `<name>_live` fork
  const pairRefused = (needs) => window.OutputPane?.showError?.('<span class="badge bad">pair not timed</span> ' +
    '<span class="se-reason">' + esc("needs " + needs) + "</span>");
  async function builtFirst(after) {
    const LP = window.LaunchPanel;
    if (!LP || !LP.ensureBuilt) return true;
    const needs = await LP.ensureBuilt(after);
    if (needs) pairRefused(needs);
    return !needs;
  }
  /** Time against… from the picker, whose b side is the build on screen: one that is not whole builds first, and the
   *  pair then times the patch on top of the build that landed, against the version picked (a build never moves the
   *  pin, so a pinned reference picked is still the pin after it). */
  async function timeAgainstOnScreen(st) {
    if (!st) return null;
    if (!st.bVersion) {
      const kernel = kernelNow(), fn = st.fn;
      if (!(await builtFirst(null)) || kernelNow() !== kernel || fnNow() !== fn) return null;
      st = Object.assign({}, st, { name: nameNow(), top: topNow() });
    }
    return timeAgainst(st);
  }
  /** The saved state `bVid` of the build on screen against its earlier saved state `vid` in one dispatch, as Time
   *  against… times it with that state picked, both sides at the plan and shape on screen (pairloop.js, a go's time
   *  "against" a version). b's outputs are judged against a's by name (outputs "same", serve/pair_verdict.py), so
   *  the call needs no [expected] outputs. The card shows it as it shows a person's pair. -> the reply, or {why}
   *  when no pair can be sent now. */
  async function timeAgainstState(vid, bVid) {
    const why = doorWhy();
    if (why) return { why: "no pair can be timed now: it needs " + why };
    const LP = window.LaunchPanel;
    const plan = LP && LP.plan ? LP.plan() : null;
    const planName = (plan && plan.plan_name) || "main", shape = ((plan || {}).summary || {}).shape_name || "";
    const top = topNow();
    const r = await timeAgainst({ name: nameNow(), fn: fnNow(), other: "v:" + vid, bVersion: bVid || null,
                                  aPlan: plan, aPlanName: planName, aShape: shape, bPlan: plan, bPlanName: planName,
                                  bShape: shape, top, gpu: runGpuType(), same: true, loading: false });
    return r || { why: "no pair can be timed now: it needs the pair in flight to finish" };
  }
  /** A pending reply (a pair that outlived its wait): read until it is done. */
  async function settle(r) {
    for (let i = 0; r && r.pending && r.id && i < 450; i++) {
      await new Promise((res) => setTimeout(res, 2000));
      const t = await Panes.httpPost("api/run_result", { id: r.id });
      r = t && t.json ? t.json : r;
    }
    return r;
  }
  // the status line a pair leaves, marked with its slot so a removed card takes its line with it (drop)
  function verdictHtml(r, slot) {
    const badge = (cls, t) => `<span class="badge${cls}" data-bp-slot="${slot.id}">${t}</span> <span class="se-reason">`;
    if (r && r.ok === true && r.pending) return badge("", "pair") + `${esc(STILL_RUNNING(r))}</span>`;
    if (r && r.ok === true) return badge("", "pair") + `${esc(r.text || "timed in one dispatch")}</span>`;
    if (window.Boundary && Boundary.gpuLimitCut(r)) return Boundary.gpuLimitHtml(r, `data-bp-slot="${slot.id}"`);
    return badge(" bad", "pair not timed") + `${esc((r && r.error) || "the server did not answer")}</span>`;
  }
  async function dispatch(key, req, fn) {
    if (INFLIGHT) return null;
    const slot = slotOf({ startedAt: performance.now(), req, reply: null, stored: null, busy: true, onScreen: "b",
                          epoch: epochNow() });
    RESULTS.set(key, slot);
    INFLIGHT = { key };
    const subject = nameNow() + "|" + fnNow();
    // the launch pane's verbs wait while the pair holds the GPU, as they wait for each other
    const LP = window.LaunchPanel;
    const release = LP && LP.holdBusy ? LP.holdBusy("pairing") : null;
    const OP = window.OutputPane;
    const clock = window.BuildProfile && BuildProfile.dispatch
      ? BuildProfile.dispatch({ verb: "pair", trigger: "time against" }) : null;
    // the cancel stops this request by its id (serve/cancel.py), as a launch press's chain does
    const cancel = req.cancel_id && LP && LP.cancelChain ? ` <a href="#" class="ed-cancel lx-cancel" data-cid="${
      esc(req.cancel_id)}" title="stop this pair on the server" data-ks-act="cancel-chain">cancel</a>` : "";
    const spin = OP && OP.showBusy ? OP.showBusy(esc("timing " + sideName(req.b) + " against " +
      sideName(reqSide(req.a)) + " in one dispatch") + "&hellip;" + cancel, { op: "pair", clock }) : null;
    if (OP && OP.selectTab) OP.selectTab("timing");
    repaint();
    let r = null;
    try {
      const t = await Panes.httpPost("api/bench_pair", req);
      r = await settle(t && t.json ? t.json : { ok: false, error: t && t.sent === false
        ? "server unreachable" : "malformed response (HTTP " + (t && t.status) + ")" });
    } catch (e) {
      r = { ok: false, error: String((e && e.message) || e) };
    } finally {
      INFLIGHT = null;
      if (release) release();
    }
    slot.busy = false; slot.reply = r;
    // an "open" of a stored pair while this one ran gives way to it: the newest event is the card
    EVENTS.cancel();
    RESULTS.set(key, slot);
    if (r && r.ok === true && !r.pending) {
      clock && clock.painted && clock.painted();
      // its own subject in the browser history, never a run's (outputpane_render.js subjectOf); a pair with no
      // call has no time to remember
      const R = window.OutputPaneRender;
      if (R && R.recordTiming && CALLED.includes((r.timing || {}).call)) R.recordTiming(r, fn, (r.b || {}).median_us);
    } else clock && clock.abandon && clock.abandon((r && r.error) || (r && r.pending ? "still running" : "pair refused"));
    // the line belongs to the kernel it was pressed on: another kernel's line only loses its spinner
    const here = nameNow() + "|" + fnNow() === subject;
    if (spin != null && OP && OP.clearBusy) OP.clearBusy(here ? verdictHtml(r, slot) : "", spin);
    LEDGER.gen++;
    repaint();
    return r;
  }

  // ----- the cards

  function staleWords(slot) {
    const e = epochNow();
    return slot.epoch != null && e != null && slot.epoch !== e
      ? "This pair timed an earlier build of the working copy." : "";
  }
  // the card, with its slot for its fold (timingpane.js paintTiming)
  function cardOfSlot(slot) {
    if (!slot) return null;
    const o = { onScreen: slot.onScreen, req: slot.req, stale: staleWords(slot), startedAt: slot.startedAt };
    // a stored pair whose read waits for the kernel's verify upgrade (Panes.benchLedger): not yet, no error
    const card = slot.held ? { kind: "dispatch", state: "wait", label: "a stored pair, read once the upgrade lands",
                               waitWords: HELD_WORDS, startedAt: KElapsed.start(slot) }
      : slot.busy ? busyCardOf(slot.req, o) : slot.stored ? storedCardOf(slot.stored, o) : cardOf(slot.reply, o);
    return card && Object.assign(card, { slot: slot.id });
  }
  /** The Time against… card of the kernel on screen, or null (none, or a look). */
  function cardFor() {
    if (looking()) return null;
    return cardOfSlot(RESULTS.get(keyFn(nameNow(), fnNow())));
  }
  /** The ✕ on that card, unless it runs: the pair leaves with an "open" still reading and its status line, which
   *  clearBusy's refused door ends with no op out. */
  function drop() {
    const key = keyFn(nameNow(), fnNow()), slot = RESULTS.get(key);
    if (!slot || slot.busy) return;
    RESULTS.delete(key);
    const line = document.querySelector("#opVerdict [data-bp-slot]");
    if (line?.dataset.bpSlot === String(slot.id)) window.OutputPane?.clearBusy("", null, { refused: true });
    repaint();
  }

  // ----- Compare with a state (outputpane_profile.js timingPair): its "different GPUs" answer offers this

  /** The pair that timed T's B against T's A, or null. */
  function stateCard(T) {
    if (!T || !T.p || !T.a) return null;
    return cardOfSlot(RESULTS.get(keyState(nameNow(), T.a.fn || fnNow(), T.p.b, T.a.rid)));
  }
  /** "Time both in one dispatch": B's state as the pair's a, the working copy as its b (the card's A). */
  function timeBoth(T) {
    if (!T || !T.p || !T.a || INFLIGHT || looking()) return null;
    const name = nameNow(), fn = T.a.fn || fnNow();
    const v = (T.d && T.d.vs) || {};
    // the same-board hint repeats the two runs' launches (serve/ledger_ops.py _same_board) when their rows can
    const hint = v.same_board_pair && typeof v.same_board_pair === "object" ? v.same_board_pair : null;
    const a = Object.assign({}, hint && hint.a ? hint.a : { function: fn });
    const b = Object.assign({}, hint && hint.b ? hint.b : { function: fn });
    delete a.patch_id;
    a.function = a.function || fn;
    a.version_id = T.p.b;
    b.function = b.function || fn;
    delete b.version_id;
    const top = topNow();
    if (top > 0) b.patch_id = top; else delete b.patch_id;
    // both sides are this kernel: one plan when they name the same one (the plan on screen), else unknown
    const LP = window.LaunchPanel;
    const t = timedNow((a.plan || "main") === (b.plan || "main") && LP && LP.plan ? LP.plan() : null);
    const req = { name, a, b, bench: t.bench, cancel_id: newCancelId() };
    if (t.phased_timing !== undefined) req.phased_timing = t.phased_timing;
    const gpu = (hint && hint.gpu_type) || (gpuHeld() ? null : runGpuType());
    if (gpu) req.gpu_type = gpu;
    return dispatch(keyState(name, fn, T.p.b, T.a.rid), req, fn);
  }
  /** "Time both in one dispatch" from its button: the working copy, the pair's b side, builds first when it is not
   *  whole. The pair is read from the Timing tab (OutputPaneProfile.timingPair) before the build, which clears that
   *  tab's timing; B's state stays its a side, and timeBoth reads the working copy's patch after the build. */
  async function timeBothOnScreen() {
    const P = window.OutputPaneProfile;
    if (!P || !P.timingPair || INFLIGHT || looking()) return null;
    const T = P.timingPair();
    if (!T) return null;
    const kernel = kernelNow();
    if (!(await builtFirst()) || kernelNow() !== kernel) return null;
    return timeBoth(T);
  }
  /** The newest stored pair of state `T.p.b` against A's own build, both sides this kernel, as bench_ledger {pair}'s
   *  reply with the side on screen, or null. "Time both in one dispatch" files its pair under the working copy's
   *  build, so the state's own runs never list it; the ledger's rows name each side's build. */
  async function findStatePair(T) {
    const fn = T && T.a && T.a.fn, bVid = T && T.p && T.p.b, aVid = T && T.a && T.a.version_id;
    if (!fn || !bVid || !aVid || bVid === aVid) return null;
    const name = nameNow();
    const t = await Panes.benchLedger({ name, function: fn, limit: LEDGER_READ });
    // the kernel's verify upgrade holds the ledger: the caller says "not yet" and asks again on kscope:ledger-ready
    if (t.pending) return { pending: name };
    const rows = (t && t.json && Array.isArray(t.json.entries)) ? t.json.entries : [];
    const by = new Map();
    rows.forEach((e) => {
      if (e && e.mode === "pair" && e.pair_id && (e.pair_side === "a" || e.pair_side === "b"))
        (by.get(e.pair_id) || by.set(e.pair_id, {}).get(e.pair_id))[e.pair_side] = e;
    });
    let id = null;
    // the ledger is oldest first: the last match is the newest
    by.forEach((g, pid) => {
      const side = (s) => s && { function: s.function, version: s.version_id };
      if (statePairSide({ a: side(g.a), b: side(g.b) }, fn, bVid, aVid)) id = pid;
    });
    if (!id) return null;
    const r = await Panes.benchLedger({ name, pair: id });
    if (r.pending) return { pending: name };
    const read = r && r.json;
    const onScreen = read && read.ok ? statePairSide(read.pair, fn, bVid, aVid) : null;
    return onScreen ? { read, onScreen } : null;
  }
  /** A stored pair (bench_ledger {pair}) shown in a state's compare: vs refused a pair run (pair_run). */
  function adoptStoredForState(T, read, onScreen) {
    if (!T || !T.p || !T.a || !read || read.ok !== true || (onScreen !== "a" && onScreen !== "b")) return;
    const name = nameNow(), fn = T.a.fn || fnNow();
    RESULTS.set(keyState(name, fn, T.p.b, T.a.rid), { req: null, reply: null, stored: read, busy: false, onScreen,
                                                       epoch: null });
  }

  // ----- the ledger listing

  async function readLedger(name, key) {
    const t = await Panes.benchLedger({ name, limit: LEDGER_READ });
    if (LEDGER.key !== key) return;
    const j = t && t.json;
    if (t.pending) {
      // the verify upgrade holds the ledger (a reload mid-upgrade, or another tab's build): no listing and no
      // error until it lands, then kscope:ledger-ready reads again
      LEDGER.entries = []; LEDGER.groups = null; LEDGER.error = null; LEDGER.held = name;
    } else if (!j || j.ok === false) {
      LEDGER.entries = []; LEDGER.groups = null;
      // an artifact never built here has no ledger, and a failed read no reply: say nothing
      LEDGER.error = j && j.code !== "no_cubin" ? j.error || null : null;
    } else { LEDGER.entries = Array.isArray(j.entries) ? j.entries : []; LEDGER.error = null; }
    repaint();
  }
  /** A ledger belongs to a cubin this serve built. An artifact never built here, such as an inspected
   * listing, has none, so asking would only log the serve's 409 as a console error. */
  function builtHere() {
    const L = window.AppLive;
    if (!L || !L.artifact || !L.isLive) return false;
    const a = L.artifact();
    return !!(a && L.isLive(a.entry, a.file));
  }
  const preVerify = () => !!(window.AppLive && AppLive.isPreVerify && AppLive.isPreVerify());
  /** The listing for the kernel on screen; it reads the artifact's ledger once per key. */
  function ledgerFor() {
    if (looking()) return "";
    if (!builtHere()) {
      // forget the cache, so a kernel shown again after this one reads its ledger afresh
      LEDGER.key = null;
      return "";
    }
    const name = nameNow(), fn = fnNow();
    if (!name || !fn) return "";
    const OP = window.OutputPane, run = OP && OP.current ? (OP.current() || {}).run : null;
    const key = name + "|" + LEDGER.gen + "|" + ((run && run.run_id) || "");
    if (LEDGER.key !== key) {
      // the serve refuses ledger reads during the verify upgrade: keep this kernel's listing on
      // screen and read once the verified artifact lands, which repaints with a new key or this one
      if (preVerify()) {
        if (!LEDGER.key || !LEDGER.key.startsWith(name + "|")) return "";
      } else {
        LEDGER.key = key; LEDGER.groups = null; LEDGER.entries = null; LEDGER.error = null; LEDGER.held = null;
        readLedger(name, key);
        return "";
      }
    }
    if (!LEDGER.entries) return "";
    // held by the kernel's verify upgrade: say so, so a listing that never comes back (a marker a dead serve left)
    // is not silent
    if (LEDGER.held === name && !LEDGER.entries.length)
      return `<div class="se-note tm-ledger-held">${esc(LEDGER_HELD_WORDS)}</div>`;
    const count = window.KSettings ? Number(KSettings.get("timing.ledgerCount")) || 20 : LEDGER_ITEMS;
    const groups = ledgerGroups(LEDGER.entries, fn, count);
    if (!groups.length && !LEDGER.error) return "";
    // the run the Kernel time card shows: a stored one, else a timed run of yours
    const TP = window.TimingPane, cur = OP && OP.current ? OP.current() || {} : {};
    const on = (TP && TP.storedShown ? TP.storedShown(cur) : null) || cur.run || null;
    const SE = window.SassEdit, showable = (e) => !!(e.run_id && SE && SE.ledgerTimed && SE.ledgerTimed(e, fn));
    return ledgerHtml(groups, fn, fmtUs, { open: LEDGER.open == null ? groups.length > 1 : LEDGER.open, error: LEDGER.error, count,
      all: LEDGER.entries.length < LEDGER_READ, total: ledgerGroups(LEDGER.entries, fn, LEDGER_READ).length, showable,
      shown: (e) => !!(on && e.run_id && on.run_id === e.run_id && (!on.stored_side || on.stored_side === e.side)),
      at: (e) => { const o = OP && OP.timingOther ? OP.timingOther(e) : null; return o && o.vid; } });
  }
  /** A ledger pair's "open": its stored call on the Time against… card. */
  async function openStored(rid) {
    const name = nameNow(), fn = fnNow();
    if (!rid || !name) return null;
    const open = EVENTS.begin(), key = keyFn(name, fn);
    const t = await Panes.benchLedger({ name, pair: rid });
    // a newer open, or a pair that landed meanwhile, is newer than this read
    if (!open.live()) return null;
    if (t.pending) {
      // not yet: the card says so, and kscope:ledger-ready opens the pair again once the upgrade lands
      RESULTS.set(key, slotOf({ req: null, reply: null, stored: null, busy: false, onScreen: null, epoch: null,
                                held: rid }));
      repaint();
      return null;
    }
    const read = t && t.json ? t.json : { ok: false, error: "server unreachable" };
    const work = window.AppLive && AppLive.workingVersion ? AppLive.workingVersion() : null;
    const onScreen = onScreenOf(read.pair, fn, work);
    RESULTS.set(key, slotOf({ req: null, reply: read.ok ? null : read, stored: read.ok ? read : null,
                              busy: false, onScreen, epoch: null }));
    repaint();
    const card = document.querySelector('#opBody .op-tab[data-tab="timing"] .tm-bp-card');
    if (card && card.scrollIntoView) card.scrollIntoView({ block: "nearest" });
    return read;
  }

  // A read the verify upgrade held (Panes.benchLedger) is asked again once the upgrade lands.
  if (typeof document !== "undefined")
    document.addEventListener("kscope:ledger-ready", (e) => {
      const name = e && e.detail ? e.detail.name : null;
      if (!name) return;
      if (name !== nameNow()) {
        // a held card of a kernel not on screen would wait for good: drop it, its row's "open" asks again
        for (const [k, slot] of RESULTS) if (slot && slot.held && k.startsWith("fn|" + name + "|")) RESULTS.delete(k);
        return;
      }
      if (LEDGER.held === name) { LEDGER.held = null; LEDGER.key = null; repaint(); }
      for (const [k, slot] of RESULTS) {
        if (!slot || !slot.held || !k.startsWith("fn|" + name + "|")) continue;
        if (k === keyFn(name, fnNow())) openStored(slot.held); else RESULTS.delete(k);
      }
    });

  /** The Timing tab's buttons, after each paint (timingpane.js paintTiming). */
  function wire(el) {
    if (!el) return;
    const btn = el.querySelector("#opTimeAgainst");
    if (btn) btn.onclick = () => openPicker(btn);
    el.querySelectorAll("[data-bp-open]").forEach((b) => { b.onclick = (e) => { e.preventDefault(); openStored(b.dataset.bpOpen); }; });
    // a row's "show": its time on the Kernel time card, from the ledger already read (no op, no ledger row, no history)
    el.querySelectorAll("[data-led-show]").forEach((b) => {
      b.onclick = () => {
        const e = (LEDGER.entries || []).find((x) => ledgerKey(x) === b.dataset.ledShow), OP = window.OutputPane;
        if (e && OP && OP.showStoredTiming) OP.showStoredTiming(e, { name: nameNow(), fn: fnNow(), picked: true });
      };
    });
    // the stored line's "back to newest": the card's own run again (outputpane_traces.js paintStoredTiming)
    el.querySelectorAll("[data-led-back]").forEach((b) => {
      b.onclick = () => { const OP = window.OutputPane; if (OP && OP.showStoredTiming) OP.showStoredTiming(null, { back: true }); };
    });
    el.querySelectorAll("[data-bp-both]").forEach((b) => {
      b.onclick = () => {
        const P = window.OutputPaneProfile;
        if (!b.disabled && P && P.timingPair) timeBothOnScreen();
      };
    });
    const count = el.querySelector("[data-ledger-count]");
    if (count) count.onchange = () => { if (count.checkValidity()) KSettings.set("timing.ledgerCount", Number(count.value)); };
    const led = el.querySelector(".tm-ledger");
    // A person's click is kept at once: the toggle event comes a task later, and a repaint before it (a catalog landing)
    // would draw the ledger from the state before the click.
    if (led) led.ontoggle = () => { LEDGER.open = led.open; };
    const sum = led && led.querySelector(":scope > summary");
    if (sum) sum.onclick = () => { LEDGER.open = !led.open; };
    if (POP && btn) placePicker(btn);
  }

  window.KBenchPair = Object.assign({}, PURE, {
    controlHtml, cpuOnly, doorWhy, blockedWhy, openPicker, closePicker, cardFor, drop, stateCard, timeBoth, adoptStoredForState,
    findStatePair, timeAgainstState,
    // the builds a kernel can be compared with, for the Sweep tab's picker (sweeppane.js)
    savedStates, pinnedRef, stateLabel,
    ledgerFor, openStored, wire, busy: () => !!INFLIGHT,
    // for tests: the stored results
    _results: RESULTS,
  });
})();
