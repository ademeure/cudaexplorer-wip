# VSASS: virtual registers and dynamic register variables for SASS editing

VSASS lives in the library both apps share, `studio/kerneltools/python/kerneltools/`:
`vsass.py` (the syntax, widths and the v1 allocator), `vsass_expand.py` (directives and
expressions), `vsass_precise.py` (the v2 precise allocator), `vsass_widths.py` (the operand
model), `vsass_rw.py` (its R/W tiers) and `vsass_edit.py` (the ladder below, the option check
and the register-count stamp). CUDA Explorer's `lineinfo_split/vsass*.py` and
`inline_sass/widths.py` are the same modules under their old names.
This layer makes hand-editing SASS *against a reference*
practical for both humans (editor UI) and agents (full-file CLI/API flow).

Where an agent uses it: CUDA Explorer's `sass_textedit` (`vsass` options, help topic `vsass`),
`kbox sass text-edit` (`--vsass-pressure`, `--no-vsass-precise`, `--vsass-dry-run`,
`--vsass-report`) and the KernelBox MCP's `sass_textedit` (`vsass` options). All three run
`kerneltools.vsass_edit.preprocess`, so the same edit on the same cubin gets the same
registers, refusals and bytes.

## Where it sits

```
edited SASS text  (virtual regs V/E/O/D/Q/X, UV/UD/UQ/UX + virtual predicates
   │               VP/UVP + named aliases + dynamic {a} vars)
   │  vsass_expand.expand() — directives, {expr} interpolation, .repeat, .vreg;
   │                         scratch syntax v2 (Q1.y) in, FLAT member tokens out
   │  vsass.allocate()  — vreg -> physical, whole-kernel single assignment
   ▼
concrete SASS text (physical registers only)
   │  existing textedit/assemble/oracle path (UNCHANGED — vsass is a pure
   ▼  text->text preprocessor; every safety gate downstream still applies)
cubin patch (the patch stack) → /api/sassrun ref/compare/bench
```

The one exception to "pure preprocessor never touches existing rows":
`.pressure rename` (below) may rewrite existing instructions — but only
through engine-verified renames, and every changed row is reported.

## Input language

Plain nvdisasm SASS text, extended:

### Dynamic register variables (feature 1)
- `.set a = 3` — directive line; full arithmetic expressions over the
  environment (`.set a = (a + 1) % 4`). Evaluated top-to-bottom.
- `R{expr}` / `UR{expr}` / `P{expr}` — interpolated register ids; also on
  virtual classes (`V{expr}`, `E{i*2}`, `VP{i}`). Canonical form.
- Bare single-letter shorthand `Ra`, `Rb` is sugar
  for `R{a}`; single lowercase letter only, never collides with real SASS
  register tokens (nvdisasm emits only digits after R). It is in the
  serve's `has_vsass_syntax` gate too, probed on the CODE part of each line
  only: a draft using ONLY this sugar must reach the vsass layer, and a
  human comment that says "Rb" must not drag a plain-SASS draft into it.
- Post-instruction update block:
  `FFMA R{a}, R7, R{b}, R{a} ; { a = (a + 1) % 4; b++ }` — statements run
  AFTER the line is emitted. `x = expr`, `x += n`, `x -= n`, `x++`, `x--`.
- `.repeat N [as i] … .endrepeat` — emit the body N times re-evaluating the
  environment each pass (what makes update blocks genuinely useful).
- Evaluator: Python `ast` parse with a strict node whitelist (ints, names,
  + - * / // % << >> & | ^, unary -, parens). No calls, no attributes,
  never `eval`. Same closed-evaluator philosophy as `abi.eval_dim`.
  EVERY arithmetic failure (`ZeroDivisionError`, a negative shift count,
  an overflow) is a structured `VsassError` carrying the input line —
  in `.set`, in `{expr}` and in a post-instruction update block alike.
  Bounded everywhere: |values| stay ≤ 2^64 (post-instruction update
  blocks included), expressions cap at 2048 chars (deep nesting is a
  structured refusal, never a raw RecursionError), and total EVALUATED
  lines cap at 2^20 — so a directive-only `.repeat` body cannot dodge
  the 65536 emitted-lines bound.

### Virtual registers (feature 2)

`E`, `O`, `D`, `Q`, `X`, `UD`, `UQ` and `UX` are the canonical spellings.
The old names `EV`, `OV`, `DV`, `QV`, `XV`, `UDV`, `UQV` and `UXV` remain aliases
in the same namespace. A name after a dot is a modifier, so `.E8`, `.D2` and
`.X4` stay unchanged. The app writes canonical names and preserves source text,
including old spellings.

| token | class | allocation constraint |
|---|---|---|
| `V<n>`  | general  | any free `R#` |
| `E<n>` | even     | free even `R#` |
| `O<n>` | odd      | free odd `R#` |
| `D<n>` | pair     | group `n`: `Dn`/`Dn.y` = consecutive pair-aligned `R(2m)`/`R(2m+1)` |
| `Q<n>` | quad     | group `n`: `Qn`, `.y`, `.z`, `.w` = consecutive quad-aligned `R(4m)..` |
| `X<n>` | octet    | group `n`: `Xn`, `.1`..`.7` = consecutive octet-aligned `R(8m)..` |
| `UV<n>` | uniform  | any free `UR#` |
| `UD<n>`| uniform pair  | group `n`: `UDn`/`UDn.y` = pair-aligned `UR(2m)`/`UR(2m+1)` |
| `UQ<n>`| uniform quad  | group `n`: `UQn`..`UQn.w` = quad-aligned `UR(4m)..` |
| `UX<n>`| uniform octet | group `n`: `UXn`..`UXn.7` = octet-aligned `UR(8m)..` |
| `VP<n>` | predicate | any free `P#` (P0..P6; PT is architectural) |
| `UVP<n>`| uniform predicate | any free `UP#` (UP0..UP6; UPT architectural) |

One table holds the register classes: `vsass.VREG_CLASSES`, (name,
register file, group size). Every Python list of classes derives from it,
and the JavaScript copies (the editors' tokens, the Atlas's copy) must
follow it. The uniform groups and `X` are described in
[INLINE_SASS_GROUPS.md](INLINE_SASS_GROUPS.md) (design, census, and the rules below).
UR placement follows `rsi_core.arches.ur_max_index`. It uses `UR0..UR79` on the Blackwell arches (sm_100a, sm_103a and
sm_120a) and `UR0..UR62` on older arches or when the arch is unknown.

**Scratch syntax v2.** Each group token names its OWN group: `Q0` and
`Q1` are two quads, placed independently. A member is a suffix: `.x .y
.z .w` or `.0`..`.3` on a quad, `.x .y` / `.0 .1` on a pair, `.0`..`.7`
(`.x`..`.w` for 0-3) on an octet; a bare name is the base, the same as
`.x`. `V`/`E`/`O`/`UV` are single registers and never alias a group
member; a suffix on one, or a member out of range (`D0.z`), refuses
`scratch_unit_access`. The full rules and the v1 migration (old `QVk` is
`Q(k/4)` plus member `k%4`) are in [INLINE_SASS.md](INLINE_SASS.md), "Scratch syntax
v2". Under the text, `expand()` returns FLAT member tokens, the old v1
numbering (`Q1.y` comes out as `Q5`; `expand(flat=True)` takes text
that is already flat), and `allocate()`, `Allocation.mapping`, the width
model and `options["vreg_aliases"]` all work on those. `vsass.show()`
turns a flat token back into the v2 spelling: refusals and the editor's
report (`mapping`, `aliases`, `bank`, `precise.evidence`) use it. The
rules below are written in the v2 spelling.

- **Whole-kernel single assignment**: one physical register per vreg name
  for the ENTIRE kernel, even where the vreg is dead/overwritten — chosen so
  edits stay safe across block boundaries. Liveness is taken as the UNION
  over the whole kernel.
- Group identity: `D2`/`D2.y` share a pair base; `Q1`..`Q1.w` share
  a quad base; `UX1`..`UX1.7` share an octet base; `V5`/`E5`/`O5`/
  `D5`/`UD5` are UNRELATED names. A referenced member reserves its whole
  group.
- Widths: a scratch token in a text edit or a `__sass__` block is exactly
  as wide as its operand, or names a part that is (`width_mismatch`,
  [INLINE_SASS.md](INLINE_SASS.md) §3). Past that rule, an instruction
  consuming a wide operand starting at a vreg
  (e.g. `LDG.E.128 Q1, …`) claims the whole group. The operand's width
  `w` must fit the token's group (`group_too_narrow` names the class that
  fits), and the token must be a member aligned to the next power of two
  at or above `w` inside its group (`group_misaligned`): `.64` at an even
  D/Q/X member (`.x`, `.z`, `.4`, `.6`), `.128`/`.96` at a quad-aligned
  member. `LDG.E.64 D2.y` would also touch the NEXT group and is refused;
  a single class
  (V/E/O/UV) never takes a wide operand, in every mode, precise
  included. Predicates have no width semantics; a guard `@VP0` on a wide
  op is fine.
- **Width model.** The width above is the larger of the text suffix's
  (below) and what the caller's operand model says
  (`allocate(widths=...)`, [INLINE_SASS_GROUPS.md](INLINE_SASS_GROUPS.md)): the target
  arch's own `sass_rw` (learned + synth tiers) on the row re-spaced so no
  operand reaches another's block, plus the register file every schema
  variant takes at that operand (`register_file_mismatch`: `LDCU.64 D0`
  writes the UR file). The suffix under-claims where it is silent:
  `CS2R V0, SR_CLOCKLO` writes a pair, a TMA coordinate operand reads 3-7
  uniform registers. A row the model cannot classify refuses
  `unknown_operand_width`, with no fallback to the suffix. Inline SASS
  (bind) and the SASS editor (serve/textedit) both pass the cubin's arch
  model; with no model the suffix rule alone decides. Each width refusal
  carries its code (`vsass.WIDTH_CODES`) on `VsassError.code`, and the
  editor never escalates one to the precise or grow rungs.
- **Constant-bank index (workaround).** The index register of
  `c[bank][URn+imm]` is one register (a 32-bit byte offset). Some sass_rw
  tiers read `URn:URn+1` there (sm_90a `ULDC`, sm_100a/sm_103a `LDCU`);
  `inline_sass/widths.classify_fixed` removes that over-read for the
  width model and for bind's ownership and definite-assignment checks,
  until sass_rw's rule reads one register.
- The width is read **per operand ROLE**, not once per row: the data
  operand of `LDG.E.128 Q0, [D1]` is a QUAD and its ADDRESS operand is a
  PAIR, so both halves of that row are legal. Register counts come from the
  one operand model of record, `sass-isa/tools/stall/sass_rw.py`
  (`mem_width` / `_gaddr_w`, validated against
  `nvdisasm --print-life-ranges`): `.128` → 4, `.96` → 3, `.64` → 2, the
  sub-word types (`.U8`/`.S16`/`.U32`) → 1, the packed forms (`.F32x2` → 2,
  `.F16x8`/`.BF16x8` → 4); a bracket operand is a register PAIR under `.E`
  or an explicit `.64` on the base register and a single register
  otherwise. `.256` is NOT one eight-register operand — sass_rw's 256-bit
  load/store shape lists TWO separate quad tokens
  (`LDG.E.ENL2.256 Rd0, Rd1, [addr]`), so each data operand claims 4.
- `.96` claims 3 registers and vsass has no 3-register class, so the only
  placement it accepts is a quad-aligned `Q` base: that is the sole span
  provably inside one allocated group, and it needs no assertion about
  `.96`'s exact hardware alignment rule (a `D` pair cannot span 3
  registers at any alignment).
- An UNKNOWN width suffix on a vreg-bearing row is a named refusal, never
  a default of 1 register. Numeric modifiers vsass has no width for — MMA
  shapes (`HMMA.16816.F32`), unmodelled vector counts — fail the row
  closed, because a width guessed low silently clobbers neighbours.
- Predicates are POOL-ONLY (v1 rule below) in every mode, including
  precise: with only 7 per file there is no grow, and precise predicate
  liveness is deliberately deferred — a dry predicate pool is a definitive
  named refusal (fail closed), never a guess.

### Names

A virtual register may take a name where it takes a number. `D_address`, `V-tmp` and `Qe4m3` are a pair, a
single register and a quad. The name starts right after the class with a lowercase letter, `_` or `-`, and goes on
with letters, digits, `_` and `-` up to the next space, comma or other mark, so `Vtmp1` is the name `tmp1` and never
`V1`. A word that a line of the same text defines as a label stays that label wherever it is written, so `BRA Done`
beside `Done:` still branches there, while `BRA Dtwo` with no `Dtwo:` line names a register. A first character that
is an uppercase letter or a digit makes no name: `VP0` is predicate 0, `VPx` is the predicate `VP` named `x`, and
`QNAN` stays an immediate. Every class takes a name, the old spellings too (`DVacc` is `Dacc`), and so do the
predicates `VP` and `UVP`. A `.vreg` alias is a bare word such as `acc`, while a named register always has its class
in front, as `Vacc` does.

- A name is one register wherever it is written, and its members are written as a number's are (`Qe4m3.y`,
  `D_address.y`). One name under two classes is two registers, as `D1` and `Q1` are: `D_x` is a pair and `Q_x` a
  quad, and neither is part of the other.
- A `-` followed by a digit ends a name, so `[D_addr-0x10]` is `D_addr` minus `0x10`, while `V-tmp` is one name. To
  put a digit after a separator, write `_`, as in `V_1`.
- A name is read only in code. It is never read after `#` (`#Dsize` is a `[sass_defines]` value), after a `!` in front of a register class (`!Dsize` is the last use of the binder `Dsize`,
  while `!VPx` still negates the predicate `VPx`), after a backtick or `(` (`` `(Dot_kernel) `` is a symbol), inside
  an `{expr}` or an update block (`R{Xtile*2}` reads the variable `Xtile`), on a `.`-directive or label line of a
  listing (`.global Dot_kernel`, `Dot_kernel:`), or in a comment, a text edit's `#` lines included
  (`# qrc-source-kernel Dot`). In Inline SASS, a binder named like a named predicate wins: with a binder `VPtr`, an
  operand's `!VPtr` stays that binder's last use, as before names, while a guard's `@!VPtr` negates the predicate
  `VPtr`.
- The SASS editor page asks Python where a draft names registers. A draft may name a register when a class
  at a token start is followed by a lowercase letter, `_`, or a `-` that no digit follows. For such a draft the page
  sends its preview dry run when the serve advertises the dry run, the pane is open and previews are on. If the page
  read the serve's capabilities more than two minutes ago, it reads them again first, and for a draft whose only
  vsass syntax may be a name, that read serves the dry run alone and changes nothing on the page, so it comes again
  before each such dry run. Each such dry run costs the serve one read and snapshot of the base, and a per-row lint
  sent while it runs may wait a second for it. The reply says whether `has_vsass_syntax` read vsass syntax
  (`vsass.syntax`), and gives the place of each named register that Python reads, its line and columns
  (`vsass.named_spans`).
  - For a draft in which the page itself reads no vsass syntax, the page shows a reply only when Python reads a named
    register in it, as a preview or as the vsass step's refusal. So `BRA Done` beside `Done:` gets no ghost and no
    note, and keeps its lint and its refusals' row numbers. A reply that says the serve really wrote the draft is
    still reported, as it is for any draft, and turns previews off.
  - When Python reads named registers, the page keeps that verdict for the draft text it read. A name that the
    allocation places gets its dry-run ghost at each place where Python reads it, in its alias and member spellings
    too (`EVtmp` for `Etmp`, `Dacc.1` and `Dacc.y`), so a label or a `#` comment spelled like a name gets none. A
    name that the allocation does not place, such as one written only in a `.repeat 0` body, gets none either, and
    so does a member spelled `.lo` or `.hi`, as on a numbered register. Python reads no name on a `.vreg` line, so the
    name it binds (`Dsum` in `.vreg acc = Dsum`) gets no ghost there, while its alias `acc` gets one wherever it is
    written, as on main. Numbered registers keep their ghosts wherever they are written, as before names, except
    inside a name, such as the `DV1` of `Efoo-DV1` where Python reads that one name. The rows that hold a named
    register stay out of the per-row lint, so they get no lint mark and hold no auto-apply. A refusal's line numbers
    are not matched to the draft's rows, because they count the expanded text's lines.
  - After an Apply, the ghosts follow the allocation alone, as main paints them, so a label or a `#` comment spelled
    like a placed name gets one too, and a name that holds a `-` (`V-tmp`) gets none.
  - With no verdict, a named row that holds no other vsass syntax is linted as any other row is, so one that the
    assembler refuses keeps its mark, and a refusal's line numbers read as they did before names. That happens when no
    dry run was sent, when it was refused, and after an edit until the next one answers.
  - A name gets no register help on hover and no register colour, on this page or in the CUDA pane.
- Two rules keep a text that builds without names reading as before. A word that is a label in the text is never a
  register. Inside a comment, numbered tokens read as they did before names. So a word shaped like a name that is no
  register stays as written, and a numbered token inside it still reads, as the `D1` of a `#` line's `/runs/Opt-D1`
  does.
- In a text that holds a line break other than a newline or CRLF (a form feed, a vertical tab, a lone CR, U+2028 and
  the like), no row reads a name as a register, and numbered tokens read as before names. The reason is that
  sassedit's reader ends a line there, while vsass's `scratch_to_flat` and width check do not. Only a `.vreg` line
  may still bind an alias to a named register there, and before names that line was refused. In Inline SASS the
  parser applies this rule to each row part (the guard or the operands) on its own.
- `.vreg acc = Dsum` binds an alias to a named register.
- Where a register's number decides its place (a tie between registers first used on one row, the predicates, and
  `.precise on`), a named register comes after the numbered registers of its class, names shortest first and then by
  character in the order `-`, digits, uppercase letters, `_`, lowercase letters. So renaming a register can change
  which physical register it gets, as renumbering does today, and never what the program computes.
- Under the text a name is the number `vsass.NAMED_BASE` (2**63) plus the name read as a bijective base-64 numeral
  (`vsass.name_number`), so the allocator and every check work on numbers as before, and every message, listing and
  pane spells the name back (`vsass.show`). A written number from 2**63 up is refused, so a name never meets a
  numbered register: `V9223372036854775808: a virtual register's number must be below 9223372036854775808 (2**63).
  Write a smaller number, or a name such as V_tmp.`

### Named vregs (`.vreg`)
```
.vreg acc V            # auto-numbered: next unused V id (whole-file scan)
.vreg addr = UV0       # explicit binding to an anonymous vreg token
.vreg lo, hi = D2     # consecutive members from the base: lo=D2, hi=D2.y
.vreg y, z = Q1.y     # ... or from a member: y=Q1.y, z=Q1.z
.vreg q0, q1, q2, q3 Q  # auto: the members of one fresh group (q0=Qn, q1=Qn.y, ...)
.vreg lo, hi = UD2    # the uniform groups too (UD/UQ/UX, X)
```
- An explicit `= CLASSn` names members of group `n` (scratch syntax v2):
  more names than the group has members from that start refuses.
- On a one-register class, an explicit list takes consecutive registers: `.vreg lo, hi = V3` gives lo=V3 and
  hi=V4. A list that would reach 2**63 is refused, and a named register (`.vreg acc = Vsum`) takes one name.
- Names are LOWERCASE-initial identifiers (`[a-z_]\w*`): they can never
  collide with SASS tokens (opcodes/registers/labels are uppercase-initial)
  nor with the `Ra` bare-letter sugar (needs a literal `R` prefix). A name
  that shadows a `.set` variable is refused.
- Whole-file semantics: declare anywhere (never inside `.repeat` —
  refused at ANY count, including 0), use anywhere; substitution runs
  AFTER full expansion so auto-numbering sees every anonymous id the text
  really uses (including `.repeat`/`{expr}`-generated ones) and picks
  past the max, group-aligned for every group class. Explicit `= CLASSn` ids are
  reserved BEFORE any auto-numbering, so declaration order can never
  collide an auto name with an explicit one. Substitution touches the
  code part only — line/block comments and quoted strings keep the human
  name, and a comment-only use does NOT satisfy the unused-alias guard.
  Declared-but-unused aliases are refused (typo guard).

### Comments

`//` ends a line. A `/* … */` block comment carries ACROSS lines: from the
`/*` to the matching `*/` everything is comment — directives, `{expr}`
interpolation, update blocks, vreg tokens and alias names alike. A `/*`
inside a `//` comment or inside a quoted string opens nothing, and code
after the closing `*/` on the same line is still code. `expand()` keeps
comment text byte-identical; it only stops reading syntax there.
- Aliases expand to ordinary vreg tokens BEFORE allocation, so the
  allocator is untouched; `expand()` reports the map in
  `options["vreg_aliases"]` and `allocate*(aliases=…)` echoes it resolved
  (alias -> vreg -> physical) in `Allocation.aliases`.

## Allocator

Modes (`on_pressure`): `"strict"` (default — NEVER renames existing
physical registers; only registers with no conflicting liveness are
candidates), `"grow"` (may raise the function regcount, reported), `"fail"`
(refuse with the shortfall named), `"rename"` (may MOVE existing webs to
free a register — see below; never grows).

The serve runs an ESCALATION LADDER (default; `precise: false` opts out):

1. **v1 free pool** — a register is free iff REFERENCED NOWHERE in the
   final function text (kernels have no live-in registers at entry) and
   below the regcount. Cheapest, safest, preferred placement. The SAME
   rule allocates VP/UVP from P0..P6/UP0..UP6 (`parse_preds` hook; the
   serve's parser is classify-backed, the built-in fallback is a textual
   whole-word scan — for predicates the text IS the reference).
2. **v2 precise holes** (pool dry) — regflow-backed real liveness: a
   register the kernel USES elsewhere is still legal if its live ranges
   never intersect the vreg's whole-kernel live-union. Existing
   instructions are never rewritten. Predicates stay pool-allocated here
   (applied FIRST so classify never sees a `VP` token). R1 (ABI stack
   pointer) is never a candidate in any mode: vsass reserves it in the
   pool AND in every precise/rename target set, and the regflow engine
   independently reserves it (`R1_UNIT`).
3. **rename** (`on_pressure: "rename"` only) — pool AND holes are dry:
   evict an existing web by asking the regflow rename engine to move it to
   a register IT proves legal, freeing an aligned run for the vreg. Only
   engine-emitted, `closed_loop_verified` rewrites are ever applied, and
   the user-visible rows are derived from EXACTLY those rewrites — if the
   web's whole-token rename does not reproduce the engine's rewrite text
   1:1 on both the analysis text and the user line, the whole eviction is
   refused. Every changed row is listed in `renamed_rows`; the regcount
   never grows
   (eviction targets and vreg bases share one ceiling). Search prefers the
   fewest renames: candidate bases are ranked by how few same-class webs
   block them, one eviction is committed per round (re-measured on a
   rebuilt analysis), bounded by `_RENAME_MAX_EVICTIONS` (6). Webs welded
   into vreg-carrying rows, entry-live webs, placeholders and R1 are never
   evicted. Refusals name the shortfall (which base, which blockers).
4. **grow** (`on_pressure: "grow"` only) — fresh registers above the
   ceiling, minimal regcount raise. Last resort so occupancy is never
   spent when a hole exists. `rename` and `grow` are mutually exclusive
   intents: rename trades edits for occupancy, grow trades occupancy for
   untouched code.

Solve order: octets → quads → pairs → even/odd → general, then the
uniform file (independent) → predicates (independent files). Greedy with
aligned scanning. The UR file places its wider groups first (octets,
quads, pairs, singles) even under first-use reuse ordering, and a unit
narrower than an octet avoids a fully free aligned octet when it can
(first-fit fragments 63 registers fast). A UR unit with no aligned free
block refuses `uniform_pressure`, naming what the chosen placement left
free; UR never grows and never spills.

In-file directives: `.pressure strict|grow|fail|rename`, `.precise on|off`
— the file is the state; explicit API opts still win.

## Report

There are TWO shapes and they are not the same shape. The `Allocation`
dataclass is what `vsass.allocate*` returns to a Python caller; the serve
re-packs it into the JSON `vsass` report, and that JSON is what the CLI,
the MCP payloads and the web UI read. Fields that are flat on the
dataclass are NESTED on the wire.

### `Allocation` (the Python return value)

`mapping` (`{"V105": "R21", "VP0": "P2", …}`),
`regcount_before/after` (`after` under grow is the smallest LEGAL
declared count: highest+3, capped 255; `after` is also set when
`regcount_before` is None — see "Regcount readers"), `mode`
(`strict|grow|fail|rename|precise|precise+grow|precise+rename`), plus:

- `aliases` — `{"acc": {"vreg": "V0", "reg": "R21"}}` (named vregs).
- `evidence` (precise modes) — per placed R/UR vreg:
  `{"V0": {"reg": "R0", "occ_rows": [2], "targets_considered": 245}}`;
  `occ_rows` are indices into `Allocation.lines` where the vreg's web
  closure occurs, `targets_considered` is the size of the engine's legal
  target set the choice was drawn from (0 marks a pair/quad member never
  named in a row — constrained only through its group base's welded
  query). This is the audit trail that the placement came from the
  engine's forbidden-mask clauses, not from a pool guess.
- `bank_conflict_rows` — per placed R-class vreg, the chosen register's
  bank score (see "Bank-aware placement" below); `bank_model` names the
  model that scored it.
- `renamed_rows` (rename mode) — `[(line_index, old_line, new_line), …]`,
  indices into `Allocation.lines`: the caller MUST surface these, because
  this mode rewrites the user's kernel, not just vreg tokens. A row
  evicted twice reports once (first old, last new).
- `pool_source` (ScratchPool allocations only — see "Scratch pools") —
  per placed vreg, where its register came from: `"entry"`,
  `"released@<row>"` or `"grown"`. Empty when no pool was given.

### The wire report (`/api/sass_textedit` → `vsass`)

`kerneltools.vsass_edit.preprocess` builds this (the serve adds `occupancy` from the artifact's launch). Optional keys are
absent, never null.

```json
{
  "env": {"a": 3},
  "expanded_lines": 41,
  "file_options": {"on_pressure": "grow", "precise": true},
  "mapping": {"V0": "R21", "VP0": "P2"},
  "mode": "precise+grow",
  "regcount": {"before": 40, "after": 43},
  "aliases": {"acc": {"vreg": "V0", "reg": "R21"}},
  "bank": {"model": "2-way parity (measured sm_89/sm_100a/sm_120a; assumed elsewhere)",
           "conflict_rows": {"V0": 0, "E2": 1}},
  "precise": {"used": true, "arch": "sm_120",
              "evidence": {"V0": {"reg": "R21", "occ_rows": [2],
                                  "targets_considered": 245}}},
  "renamed_rows": [{"index": 7, "old": "…", "new": "…"}],
  "renamed_row_count": 1,
  "occupancy": {"…occupancy.advise…": "…"}
}
```

Where it differs from the dataclass:

| dataclass | wire |
|---|---|
| `regcount_before` / `regcount_after` | `regcount.before` / `regcount.after` |
| `evidence` | `precise.evidence` (only when precise RAN) |
| `bank_model` / `bank_conflict_rows` | `bank.model` / `bank.conflict_rows` |
| `renamed_rows` as `(index, old, new)` tuples | objects `{index, old, new}` |

`precise` is present whenever the precise stage was tried: `used: true`
carries `arch` and `evidence`, `used: false` carries `fallback` (why the
engine could not model the input) and no evidence.

A dry run's report also carries `syntax`: true when `has_vsass_syntax` read vsass syntax in the text, and false when
it read none, and then the report is only `mapping: {}`, `syntax` and a `note`. With `syntax` true it also carries
`named_spans` (`vsass.named_spans`): for each named register it reads, the 1-based line of the text it read (after an
`import_format` conversion, if any) and the 0-based start and end columns of the whole token as written, its class,
name and member included (`DVacc.y`), counted in code points. The page counts them again in UTF-16 units, as Monaco
does, where a character such as an emoji takes two. Only a direct use counts, as `Dsum` is one: a `.vreg` line is not
listed, and neither is a use of the alias it binds. A dry run that the vsass step refuses carries `named_spans` beside
its error too.

`env`, `expanded_lines`, `file_options` and `occupancy` exist only on the
wire — they come from `expand()` and from the occupancy advisory, not from
the allocator. `occupancy` rides along only when the regcount changes, and
is ADVISORY: it never gates an edit, and it returns its own
`{"unknown": …}` shape when the arch, the block dims or the before-count
cannot be read.

## Bank-aware placement (heuristic)

An SM reads GPR source operands through a BANKED register file. When two
or three source operands of ONE instruction sit in the same bank, the read
costs an extra issue cycle unless a `.reuse` latch covers it. When the
allocator has several registers it may legally use, it prefers one that
shares a bank with fewer of the other source operands.

**This is a PREFERENCE, not a correctness claim.**

- It only ORDERS candidates that are already legal in the current mode
  (pool, precise, grow). It never makes an illegal placement legal, never
  softens a refusal, and never changes a refusal message.
- The order is total and deterministic: `(registers the declared count N
  does not back, bank score, lowest register index)`. Under `grow` the first
  term counts the registers from R(N-2) up to the group's last one, and it
  comes first, so the preference can never buy a cleaner bank with
  occupancy, and the answer stays the smallest legal raise. In the other
  modes it counts from R(N) up, which no legal candidate reaches, so only the
  bank score and the index decide. An all-zero score leaves the pre-bank
  answer (lowest index) unchanged.
- Class constraints come first, always. `E`/`O` parity, `D`/`Q`
  alignment, the R1 reserve and the engine's own target set are filters;
  the bank score only orders what survives them. For an aligned `D`/`Q`
  group both banks occur inside the group, so the score is usually
  constant there and the index decides.
- The scheduler of record (`sass-isa/tools/stall/sass_sched/`) does not
  re-derive `.reuse`: it decodes the nibble only as a yield-prediction
  feature, strips it over a rescheduled window, and never generates it.
  vsass changes no control bits.

**Bank model and provenance.** 2 banks, selected by register PARITY
(`reg % 2`), for Volta and later (sm_70+, which covers every architecture
this repo ships). The model is taken from the published microbenchmark
literature (Jia et al., *Dissecting the NVidia Turing T4 GPU via
Microbenchmarking*, 2018); pre-Volta parts used 4 banks (`reg % 4`).
**Silicon-verified on three parts.** The wiki measured the
bank map directly: sm_89 [A:E0084], sm_120a [A:E0085] and **sm_100a
(B200) [A:E0521]** are all 2 banks by register PARITY. On B200 register
pairs differing mod 4, mod 8 and mod 16 all cost the same +1 issue cycle
(`FADD Rd,R28,R30` = `R28,R32` = `R28,R36` = 2.002 cy/op) while opposite
parity is free (1.004), so it is parity and nothing finer; a 3-distinct-
even-source `FFMA` costs 3.000. E0521 also measured that **a bank
conflict costs the WARP, not the SM**: with two warps per SMSP the
conflicted stream does not slow down per warp (3.000 -> 3.019) while a
conflict-free one doubles (1.004 -> 1.944), because the second warp
issues in the conflict cycles. **sm_90a and sm_103a are NOT-EVALUATED
for this claim** — the model is assumed there, not measured. Nothing
else in the monorepo models operand-collector bank conflicts.

**How a row is scored.** For one vreg and one candidate register, the
score is the number of rows where the vreg appears as a SOURCE operand
beside at least one other source GPR in the candidate's bank. Source
operands are read textually (`vsass.source_tokens`): the origin token,
the control span and a guard predicate are stripped, the first operand is
the destination when it is a bare register token, and everything else is a
source. Uniform registers (`UR`), predicates and `RZ` are never scored —
they are not GPR-bank reads. An operand carrying `.reuse` does not re-read
the register file and is not counted. This parser may be wrong on an
exotic row; the cost of that is a worse tie-break and nothing else.

**Report.** `Allocation.bank_conflict_rows` maps each placed R-class vreg
to the chosen register's score, and `Allocation.bank_model` is the one-line
model name. The serve echoes both in the vsass report as an ADDITIVE
field:

```json
"bank": {"model": "2-way parity (measured sm_89/sm_100a/sm_120a; assumed elsewhere)",
         "conflict_rows": {"V0": 0, "E2": 1}}
```

## Scratch pools (region edits)

`allocate()`'s v1 free rule ("referenced nowhere in the text") is only
sound for a WHOLE kernel. A block of rows spliced into a live function —
the inline-SASS engine ([INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md)) — sees just its own
rows, so every register the enclosing function holds live would look
free. For that caller `allocate(..., pool=ScratchPool(...))` replaces the
rule with facts the caller proved with regflow liveness:

```python
pool = vsass.ScratchPool(
    r={6, 8, 10},          # free at the region entry (live neither in
    ur={0, 1, 2},          #   nor out, minus bound regs, R1, reserve)
    p={3}, up=set(),       # predicate files: seed sets, no timeline
    release_r={9: 2},      # unit -> first row index it is free FROM
    release_ur={},         #   (a `!x` on row k records k+1)
    grow_above=None,       # grow: R units >= this are fresh (else refuse)
    unreadable_r=set())    # R units a read may not reach (see `reach` below)
alloc = vsass.allocate(lines, regcount=rc, reserve_r={rc-1, rc-2},
                       pool=pool)
alloc.pool_source         # {"V0": "entry" | "released@2" | "grown"}
```

Semantics:

- A unit is a candidate only when the pool lists it: free at entry,
  released at or before the vreg's FIRST row, or (mode `grow`) at or
  above `grow_above`. Everything else is busy. UR never grows. Grow
  admits only FRESH units: a unit on the release timeline is bound
  until its release row, so grow never takes it early.
- A grown count is the highest register used plus 3, never below the declared
  one, and candidates rank by that count first, so a register the declared count
  backs always comes before one it does not. A raised count moves the two
  registers it reserves up with it, so growth may use R(N-2) and R(N-1) of the
  declared count N, except one at or below the highest register the function
  names (`reserved_r`). The inline-SASS binder and the text edits allocate with the
  two kept out first and, where that raises the count, once more with them open, and
  keep the lower count (`lowest_count`), because a wider choice alone can push an
  aligned group higher. The binder keeps both closed in a function where any block
  spells a raw register of any file (`bind.spells_raw`): each block is bound against
  the compiled program, where a raw value that one block writes and a later block
  reads is not live, and opening them changes the allocation of a block between
  them, which could then put a name on that value's register.
- A name whose rows touch more registers than its group by the operand model
  (`OperandWidth.reach`: a `.U32` address index counts as a pair) never
  takes a base from which they reach a unit of `unreadable_r`.
- The rows' own physical registers, `R1`/`RZ` and `reserve_r` stay
  blocked whatever the pool says. Exception: a RELEASED unit may be named
  by the rows (its `!x` row is where the text names it) and may be live
  INTO the region — the caller verified the release (no alias, dead
  after the region) before it entered the timeline; vsass only enforces
  the row order.
- A pair/quad is judged at the earliest row any of its members appears on
  (the whole group is placed at once — conservative).
- A pool needs a known `regcount`, and `grow` with a pool needs
  `grow_above`; both otherwise refuse by name.
- A dry class refuses with the POOL in the message: the entry set, the
  release timeline, the growth rule and the vreg's first row.
- `pool=None` is the pre-pool allocator: every register that no row names and
  the reserve leaves is free.
- The predicate files seed from `pool.p`/`pool.up` (no release timeline:
  `!` can never free a predicate — `$`-bound predicates are refused
  upstream).

The inline-SASS binder composes the pool with the `parse=` live-union
hook (every row's footprint is widened by the region's live sets), so a
pool bug and a liveness bug must BOTH happen before a live register is
handed out.

## Agent-facing full-file flow (the crucial deliverable)

Without a serve: `kbox sass text-edit k.cubin --dump-only --text-out k.sass`, edit, then
`kbox sass text-edit k.cubin --from-file k.sass -o k2.cubin` (the KernelBox MCP's
`sass_textedit {cubin_b64, dump_only}` and `{cubin_b64, text, vsass}` are the same over MCP).

- `POST /api/sass_textedit {name, function, dump_only: true, base: true}` → the
  artifact's full editable SASS (`[0xPC]`/`[NEW]` origin rows) +
  `{base_sha256, n_instructions, regcount, active_patch}`. A plain
  `dump_only` shows the active patch read only, with no `base_sha256`
  while a patch sits above the edit base.
- `POST /api/sass_textedit {name, function, text, base_sha256, vsass?}`
  → full edited file (vregs/dynvars welcome): the server runs vsass, then
  the EXISTING oracle-gated textedit/patch path (never a parallel
  writer). `base_sha256` must echo the dump's stamp (drift = 409).
  Response carries the vsass report + patch id + version id, so
  `/api/sassrun {ref, compare, bench}` composes immediately.
- ITERATION MODEL: applies are base-relative (each apply reconciles the
  FULL file against the pristine base), so the loop is edit-the-same-file
  → re-apply → run; a fresh `dump_only` with `base: true` while a patch
  is active returns the pristine text and says so (`active_patch`). Both requests are plain
  JSON, so an agent drives them directly or over MCP.

## Implementation notes

- **Insertion seam**: `serve/textedit.py _op_sass_textedit` apply mode,
  BEFORE `sec.textedit_cubin` — the posted `.hsass` text is preprocessed
  (`[0x…]`/`[NEW]` origin tokens pass through untouched), then the whole
  existing chain (dehumanize → retarget-branches → sched fill → oracle →
  patch stack → version snapshot) runs unchanged.
- **Free-pool defs/uses**: `sass_rw.classify` (sass-isa/tools/stall/
  sass_rw.py) — THE operand model, pair/quad/MMA widths validated against
  `nvdisasm --print-life-ranges`. Virtual tokens are masked to RZ/URZ
  (registers) and PT/UPT (predicates) before classify. UNKNOWN opcodes
  fail the allocation closed, except a tiny GPR-free control allowlist
  (BSYNC/BREAK/KILL — B-register only; BSYNC is genuinely missing from
  the RULES table). classify reports P/UP names in reads/writes — the
  serve's `parse_preds` collects them for the predicate pool.
- **Budget law** (`sass-isa/tools/stall/regflow/budget.py`, measured on
  silicon): at declared regcount N the usable registers are R0..R(N-3).
  It was measured on sm_100a only, and growth relies on it on every other
  architecture too. The serve reserves the top two (`reserved_r`); a grown allocation's
  `Allocation.regcount_after` IS the law-satisfying count (highest+3,
  capped 255 — highest+1 would under-declare by two and trap), and the
  serve patches BOTH regcount sites via
  `kerneltools.sassedit.reschedule.set_regcount_bytes` (EIATTR + sh_info — the driver
  allocates from the EIATTR; patching one site alone is an
  ILLEGAL_INSTRUCTION trap).
- **Regcount readers**: `declared_regcount` (sh_info high byte) can be 0
  on real cubins — fallback 1: `cuobjdump --dump-resource-usage`;
  fallback 2 (allocator-level): ceiling = max-seen register + 1, provably
  inside the declared count by the same budget law. Fallback 2 is only
  sound if the cubin ends up DECLARING a count that backs it, so an
  allocation made against it names one: `regcount_after` = max-seen
  (widened for wide operands, and never below R1) + 3, capped 255, and the
  serve patches it exactly as it patches a grow. A successful allocation
  therefore never reports `regcount_after: null` — reporting none left the
  placement unbacked, which traps on a function whose true declared count
  is small.
- **v2 precise mode** (`vsass_precise.allocate_precise`): each
  vreg group parks at a high placeholder (R254 down, 3-reg guard gaps,
  class-aligned), `regflow.rename.KernelAnalysis(mode="full")` over the
  edited rows (labels `L_xxxx` → numeric tokens so the direct-branch
  resolver maps them; NEW rows get synthetic addresses in a disjoint
  range) answers `rename_query` per placeholder closure — the engine's
  own clause-exact forbidden masks, wide-op welding, alignment. Parity
  (E/O) and group-base intersection are vsass's post-filters. Each
  choice is COMMITTED by whole-token substitution + analysis REBUILD, so
  later groups see earlier placements as real registers (~6-20 ms per
  group on a 360-row kernel; whole gemv_v0 run 61 ms). Engine refusals
  (`entry_web` = vreg read on a path with no def, `cfg_unresolved`,
  unknown roots, sm_8x hidden-descriptor arches) surface as
  `PreciseFallback` → the ladder falls back (grow) or augments the
  strict refusal (report carries `precise.fallback`). Two vregs MAY
  share one register when their live-unions are provably disjoint —
  that is the feature, not a bug (measured: dead-write V0/V1/E2 all
  landed in hole R0 on gemv_v0 at unchanged regcount 40).
- **rename mode**: built INSIDE `allocate_precise` (same
  placeholders, same measure/commit machinery) — it engages per group
  only after the strict-precise measurement finds no in-ceiling base.
  Eviction candidates are found by unit census (same-class webs whose
  units overlap a base's missing positions), vetted by `rename_query`
  (use_batch), applied with an explicit `to=` target chosen so the
  SHIFTED closure stays under the ceiling and off reserve/placeholders/
  the span being freed. The engine's `rewrites` update the analysis
  texts; the same simultaneous whole-token substitution updates the
  user-visible lines (code part only). Measured on gemv_v0 + span-live
  V0 + a planted single-web R15: one eviction, V0 -> R15, regcount 40
  unchanged.

## Non-goals (current)

Precise predicate liveness outside Inline SASS (VP/UVP are pool-only there; dry pool = named
refusal, fail closed — add real predicate webs only when a kernel
actually needs an 8th predicate).
Multi-web JOINT eviction planning (rename mode is greedy one-web-per-
round, capped; F2 solve_groups exists if a real case needs a joint move).
Instruction scheduling changes — the resched op owns stall/yield bits.
Cross-function allocation — per-function only.
Spilling — regflow renames/places, never spills; vsass inherits that.

### Inline scratch across loop iterations

The region allocator accepts validated `loop_spans` in expanded instruction
indices. Inline SASS passes one span per backward branch that closes a loop.
For a backward branch that closes no loop (a step placed out of line), it
passes `widen_lifetime`, which widens only the groups that are live across
the step ([INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md)). With `reuse_vregs=True`, every R/UR group's closed reference interval
that intersects a loop reserves the full header-to-latch span, recursively
including enclosing loops. Widening happens before pool-release eligibility
and placement. Thus an entry value used again on the next iteration cannot
share storage with a later loop temporary. Pair/quad members share their union
interval; disjoint loops and post-loop temporaries may reuse storage. Without
`live_rows`, predicate scratch remains reserved for the whole block. Inline binding separately proves
definite initialization using the CFG; a write reached only through a back edge
does not initialize the first iteration. Physical asynchronous hazards remain
the scheduler's responsibility.

### Inline scratch by liveness

Inline SASS gives the allocator each scratch name's own busy rows (`live_rows=`), and two names
may share a register when no row has both busy. Bind computes the rows on the block's control-flow graph
(`bind._live_rows`): a name is busy from the rows that write it to the last row on each path that may
read it. A guarded write ends no lifetime, a row whose footprint the R/W model cannot give reads every
name on it, and a row that moves a predicate bank reads every virtual predicate. The rows where an
asynchronous access is still pending are busy too, on every path (`bind._pending_rows`), as a
preference: the first attempt keeps them, and the fallback attempt drops them. Virtual
predicates follow the same rule, and one that a late-reading row names (`barrier_rules.reads_late`,
such as a guarded UTMALDG) stays busy to the block's end, because no wait covers that read.

So the binder needs to know nothing about roles. The names of two ways of a branch that do not rejoin
inside the block, such as two roles behind one dispatch, are never live on the same row, and they may
take the same registers wherever their rows lie in the text. Several things can still keep such names
apart: a loop around both ways, because each name then holds its register over the whole loop
(below); a step placed out of line that a name is live across, whose widening holds every row up to
the step's branch and so covers the other way where it lies between; a hold to the block's end, on
the rows after the held name's first row (a late-read predicate, or every UR name and uniform virtual
predicate of a block that may split the warp); the bound of "Never more registers than before", where
the old answer stands; and the placer's own constraints and preferences (parity, bank score, the
reuse distance). A name that is live across the branch is busy
on every way that may read it, so it keeps its one register there, and so does a name of a shared
prologue or of a row that both ways run. One name is one register in the whole block: a value never
moves, and a value that must reach another role has to live in a name that both roles see.

Liveness never frees a register earlier than the row model above does inside a loop or across a step
placed out of line, in any block that fits that way (the one exception is "Reuse inside a loop, only
under pressure" below). A name that touches a merged loop span is busy on the whole span, and
`widen_lifetime` adds its rows as it does without `live_rows` (`_span_rows`). In a block whose own
branch may split the warp (`bind._split_hold`), every UR and UP name stays held to the block's end,
as before.

**Which free register.** A dead register is reused, but a write to a register waits for the last write
or read of that register (`kernel_floors.py`, the WAW and WAR offsets), so reuse right behind another
name can cost cycles. Among the registers that cost the same, a name therefore takes the one that no
other name uses within `REUSE_GAP` rows along the control flow, forwards and backwards, and where none
is that clear, the one whose nearest use lies farthest away.

**Never more registers than before.** A register the binder touches is one that ktime and later
blocks cannot have, so neither liveness nor the distance may cost one. Bind first computes the answer
that the binder gave before it allocated by liveness: each group is reserved from its first row to its last, or to its
last pending row (`bind._whole_rows`), the first attempt and pressure mode that fits wins, and of the
run under `reserve_r` and the run under the grown reserve the lower count wins. The fits by liveness
are bounded by that whole answer. They run on the attempts up to its own, they take no uniform
register or predicate that it leaves untouched, and no R register of the pool either where it keeps
the count (`bind._within`). A fit by liveness wins only where it keeps the count as the old answer
does, or needs a lower count. Where the old answer keeps the count, the fit with the distance is tried
first, and the fit without it (`reuse_gap=0`) only when the first fails or raises the count; where the
old answer grows, only the fit without the distance is tried, because the distance spreads names over
registers, and R registers of the pool that the old answer left untouched may then be used for the
lower count. Otherwise the old answer stands (`bind._allocate`). So a
block touches no UR, P or UP register that it did not touch before, and its R count never rises. A
block that had no fit under the old answer has the whole pool.

**Reuse inside a loop, only under pressure.** Holding a name over its loop's whole span is more than
its liveness asks: a temporary of one iteration is dead before the iteration ends. So a block with a
loop that has no fit by any rung above gets one more (`bind._allocate`'s last rung, `free_in_loops=`).
In it a virtual register is busy only on the rows where it is live, inside a loop too, where the
control-flow liveness already follows the back edge: a value that the next iteration reads stays busy
around the loop. Three things keep the whole span even there, because their holds count rows from the
name's first row and say nothing about the loop's rows above it: every virtual predicate (a late read
holds one to the block's end), every name under a hold (the UR names of a block that may split the
warp, and the caller's own tokens), and the release rule, by which a name that touches a loop takes
no register that a row of the loop releases. The rung also keeps every pending row: it tries only the
attempt that reserves a pending operand, and never the fallback that drops it, so an access whose
control span sets a barrier, and which is still pending when the back edge is taken, never rests on
the scheduler's waits alone. A row written without a control span has no pending row at bind time:
its barriers and waits are the scheduler's, in this rung as in every other fit. In a block with
a step placed out of line the rung frees little, because that block's `widen_lifetime` still applies
and takes in the loop spans that a name's range touches. A block that fits by any rung above never
reaches this one, so its registers and bytes are what they were, and a block that takes it says so
in its bind report (`scratch_loop_reuse: true`). Where the rung has no fit either, the refusal is the
rung's own:
its counts are of the names that are busy together, by liveness or by a pending access, and its
`loop` detail is true only for a name
that kept the whole span. The stand-in with two roles inside one loop fits without the
rung, so the rung leaves it alone. The sweep's last line below, which turned the hold off for every
block, shows what liveness inside a loop is worth on it: 12 uniform registers in place of 21, against
a peak of 11.

The bound exists because distance costs registers. The old answer (whole-range reservation) has no reuse distance:
among the registers that cost the same (growth, bank score, and for UR the free octets a choice
keeps), a name takes the lowest one that is free on its rows. A fit that prefers a register
clear of other names' rows spreads the names out, and when it was also allowed to grow instead of
reusing a register close behind another name, 7 functions of the shipped kernels used 1 or 2 more R
registers than before (measured before the bound was added).

`REUSE_GAP = 4`, one value for R, UR, P and UP. The scheduler's tables give the size of the wait
(`tables_v10.json`, sm_120a): 1,404 write-after-write pairs with a median of 6 cycles (p90 12, max 30)
and 2,110 write-after-read pairs with a median of 2 (p90 8, max 32), while a shipped kernel's rows
stall 2.55 cycles apiece on average, so four rows cover the median wait. The measurement on the 36
shipped Inline SASS sources (35 build, and one is refused before and after) and a stand-in kernel
with two roles (once with the roles inside one loop), on sm_120a, CPU only, with predicted cycles
as the sum of the stall counts:

| distance | R touched | UR touched | P touched | UP touched | predicted cycles | functions with more stall |
|---|---|---|---|---|---|---|
| whole-range reservation | 1171 | 355 | 107 | 11 | 13,690 | |
| 0 | 1171 | 349 | 106 | 11 | 13,690 | 0 |
| 2 | 1171 | 350 | 107 | 11 | 13,688 | 0 |
| 4 | 1171 | 350 | 107 | 11 | 13,688 | 0 |
| 8 | 1171 | 351 | 107 | 11 | 13,688 | 0 |
| 12 | 1171 | 351 | 107 | 11 | 13,688 | 0 |
| 4, no whole-loop rule | 1157 | 341 | 107 | 11 | 13,745 | 1 |

The peak that is live at once on the same kernels is 881 R, 268 UR, 94 P and 9 UP. Under the bound
above the distance moves little on these kernels. From 2 rows on it saves 2 cycles (the run's
per-function table puts them in `sgemm_sass` of the `inline_sass_tour` tutorial) for one uniform
register and one predicate more than a distance of 0 takes, 8 and 12 rows take one uniform register
more for no cycle, and R does not move. The classes were not swept apart, but no value from 2 to 12
moves any class by more than two registers from a distance of 0, or by more than one from 4, so
they share the one constant, and 4 rows cover the
median wait with some room. The last line is a measurement only. It turns off the rule that a name
holds a whole merged loop span, which is a safety rule and not an option, and it shows that the rule
holds 14 R and 9 UR registers on these kernels. The stand-in shows the rule's largest cost: two roles
inside one loop keep 21 uniform registers, as under whole-range reservation, against a peak of 11 (12 without the
rule), while roles that are separate ways outside a common loop fall to their peak or close to it.
